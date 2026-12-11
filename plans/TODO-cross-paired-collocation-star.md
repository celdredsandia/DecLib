# Plan: cross-paired collocation Hodge stars of order 4 and 6

**Finished** (2026-12-11). This file is a plan, not documentation. It describes what to change, how
the changes build on the code that exists, how they are tested and
documented, and what Chris decided (section J). The work is done (steps 1
to 5, pull requests #87, #89, #94, #102, #106 and #110); the plan is kept
here as the record of the design and its decisions, and the open items are
in `TODO.md`.

Scope, as requested by Chris on 2026-12-09: a Hodge star of order 4 and 6
for rectilinear and mapped (curvilinear, non-orthogonal) structured grids
that is the high-order form of the metric-averaged star. It is built from
point values (collocation) instead of basis functions:

- the **mass matrix** `M` is a quadrature of the `L^2` inner product at the
  staggered points of the grid, with the metric read at points. On
  rectilinear grids it is the `Sbp` variant of the high-order star;
- a metric-free, sparse **cross pairing** `P`, a tensor product of the 1D
  deconvolution stencils, turns it into a star between cell integrals,
  `star = P^{-T} M`, which is exactly symmetric positive definite in that
  pairing and keeps the exact `d`.

The construction and its measurements are in
`tools/studies/cross-paired-collocation/` (`FINDINGS.md`, the scripts and
their output). It is the collocation counterpart of the MGD `CrossPaired`
star. Step 1 (the offline study in three dimensions, at order 6 and with
walls, and the table generator) is done: its results are in section C and
in section 6 of `FINDINGS.md`, and the sections below are updated to
them. Step 2 (the star on periodic axes) is done too; what it built and
measured is under step 2 in section I.

This reverses an earlier position. On 2026-12-08 the staggered
summation-by-parts star was ruled out for curvilinear grids, because its
dual cochains are norm-weighted values and not cell integrals, and because
of its positivity check on maps that are not orthogonal
(`docs/theory/hodge-star-constructions.md`). The cross pairing answers the
first point: the same mass matrix read through `P` has cell integrals on
both grids (B.4). A collocated form of the metric stencil answers the
second (B.3). Since then the `Sbp` star has been extended to orthogonal
maps, where its mass matrix needs no check; it is the `Mass` variant of
this scheme there (J.9).

Starting point: `main` with the `Sbp` variant (`HighOrderVariant::Sbp`,
its tables and `star_reduction`, on rectilinear grids and orthogonal
maps), the discrete metric (`GridMappedGeometry::grid_jacobian`), the MGD
mass star and the MGD cross-paired star with its `CrossPairing` operator.

Contents

- A. What exists
- B. The construction
- C. What the study measured
- D. Where it sits next to the other high-order stars
- E. The star
- F. Implementation
- G. Everything else
- H. Tests
- I. Documentation and order of work
- J. Decisions

---

## A. What exists

- **Metric-averaged star** (`src/stag/metric_averaged.cpp`): a point
  stencil from `kappa_AB = sqrt(g) det(g^{-1})_AB` with two-point averaged
  cross terms; second order; positive definite when a diagonal-dominance
  or Lanczos check passes. Sparse from the primal side, the other
  direction a CG solve.
- **High-order star** (`src/stag/hodge_high_order.cpp`), no materials;
  `Pam` and `Full` on rectilinear grids only, `Sbp` also on orthogonal
  analytic maps. `Pam` and `Full` compose the measure ratio with the
  deconvolution `[-1, 26, -1]/24` (order 4) or
  `[9, -116, 2134, -116, 9]/1920` (order 6) along the source cell's axes,
  and `Full` with the averages along the target cell's axes. `Sbp` uses the
  factors of staggered SBP operators, per axis the edge factor
  `A = S^T Hc S / h` and the diagonal node norm `Hn h`, with wall blocks of
  order 2 (order 4) and 3 (order 6) on the `UniformPrimal` and
  `UniformDual` layouts. Its tables (`src/stag/hodge_sbp_tables.hpp`, from
  `tools/generate_sbp_star.py`) hold `A`, `Hn`, and also `S` and `Hc` for
  the point reduction `S^T Hc` of dual-hosted data. On an orthogonal map
  the Lamé coefficients enter its diagonal norm between the two `S`
  factors (`HighOrderStar::build_sbp_metric`, assembled once; the boundary
  star, `star_reduction` and the natural data follow, with the pull-back
  helpers of `src/stag/pull_back.hpp`); maps that are not orthogonal throw.
- **MGD stars** (`src/stag/galerkin.cpp`, `mgd_basis.hpp`,
  `cross_pairing.cpp`): the `Mass` variant and the `CrossPaired` variant
  (`P^{-T} D M`, `P` the cross matrix of the two bases), with
  `HodgeStar::mass()`, `HodgeStar::cross_pairing()` and the `CrossPairing`
  operator; `P` is assembled and solved by GMRES with Jacobi.
- **Geometry:** `RectilinearGeometry` with an `AxisLayout` per bounded
  axis; `AnalyticGeometry` and `PolynomialGeometry` (CG degree 1 to 5) on a
  uniform reference grid. `grid_jacobian()` gives a Jacobian that is smooth
  across cells on polynomial geometries (sixth-order differences of the
  map) and the exact one on analytic maps.
- **High-order stars on general orthogonal maps** (the last item of the
  curvilinear geometry plan, whose decisions are now in `TODO.md`): done
  in the mass form by the `Sbp` star above, so its dual side holds
  norm-weighted values of the pull-back. This scheme is the form with cell
  integrals on both grids, on those maps and on the ones that are not
  orthogonal (J.9).

## B. The construction

Everything is done on the reference grid, where the cells are uniform and
the pulled-back components of a smooth form are smooth.

### B.1 One dimension, periodic

Two stencils, the same on the vertices and on the cell centres:

- `D`: cell integral to point value at the cell centre (deconvolution),
  `[-1, 26, -1]/24` at order 4;
- its inverse `D^{-1}`: point values to cell integrals. `D` is a
  constant-coefficient circulant with symbol in `[1, 7/6]` (order 4) or
  `[1, 1.242]` (order 6), so `D^{-1}` is a rapidly converging polynomial
  in `D` (a factor 13 per term at order 4, measured).

With `K1 = 1/(h Phi')` at the centres and `K0 = h Phi'` at the vertices:

| | star between cell integrals | mass matrix | pairing |
|---|---|---|---|
| `k = 1`, edges to dual vertices | `S1 = K1 D` | `M1 = D^T K1 D` | `P1 = D` |
| `k = 0`, vertices to dual edges | `S0 = D^{-1} K0` | `M0 = K0` (diagonal) | `P0 = D` |

`M_k = P_k^T S_k`. `M1` and `M0` are the staggered SBP stars.
`P0 d^T = d^T P1` (the stencils commute with differences), so
`S0^{-1} d~ S1 = M0^{-1} d^T M1`: the DEC codifferential of the stars
between cell integrals is exactly the adjoint of `d` in the mass matrices.

### B.2 Every degree, every dimension

For a primal `k`-cell spanning the axes `A`, whose dual cell spans the
complement `A^c`:

    G_A  = product over a in A   of D_a        cochain -> point values of the component
    T                                           the metric at points (B.3), symmetric
    M    = G_A^T  T  G_A                        mass matrix (with the pairing signs: D M)
    star = A_{A^c}  T  G_A ,  A_{A^c} = product over a not in A of D_a^{-1}
    P    = G_A (x) product over a not in A of D_a    so that  M = P^T star .

Read from left to right, the star deconvolves the cell integral along the
cell's own axes, applies the continuum star at the point, and integrates
over the dual cell along the other axes. `P` is the pairing "deconvolve
both cochains to the common point and multiply": a high-order quadrature
of `int alpha ^ beta~`, the same on every map.

Degrees 0 and `n` have a diagonal `T` (`sqrt(g)` at the vertices,
`1/sqrt(g)` at the centres). `M_0` is diagonal, and the star of `n`-forms
needs no inverse at all.

### B.3 The metric at points

`T` acts on the point values of the components, each at its own staggered
points, with `kappa_AB = sqrt(g) det(g^{-1})_AB` and the material inside,
as in the metric-averaged star. In up to three dimensions two different
components always differ by one swapped axis pair, so the cross terms need
one interpolation along each of two axes, the midpoint stencils
`I = [-1, 9, 9, -1]/16` (order 4) or `[3, -25, 150, 150, -25, 3]/256`
(order 6). Two forms of `T`, both symmetric by construction:

- **`Averaged`:** `T_AA = kappa_AA` at the component's own points, and
  `T_AB = (kappa_AB(x_A) I + I kappa_AB(x_B))/2`, the mean of "interpolate,
  then multiply" and "multiply, then interpolate". Smallest stencil. It is
  diagonal on orthogonal maps, where the star is then `D^{-1} kappa D`
  with no cross terms. Not positive definite by construction: it gets the
  check of the metric-averaged star. In 2D it stayed positive on every map
  tried; in 3D it goes indefinite on strongly skewed coarse grids (grid
  lines less than about 20 degrees apart, C.9).
- **`Collocated`:** `T = (1/m) sum_A E_A^T kappa(x_A) E_A`, where `E_A`
  brings all `m` components to the points of component `A` (its own
  component untouched). Each term is positive semidefinite because
  `kappa` is positive definite at every point, and the terms have no
  common null vector, so `T` is positive definite on every valid map with
  no check. Its diagonal blocks are wider (`I^T kappa I`), also on
  orthogonal maps, and it damps the highest grid modes: on a Cartesian
  grid its smallest eigenvalue is `1/m` where `Averaged` has 1 (C.9, C.10).

Step 1 found a third form with the positivity of `Collocated` and less of
its damping (`'split'` in the study: `kappa = diag(s)/m + kappa_r` with
`s_A = 1/(kappa^{-1})_AA`, the first part at each component's own points
and only `kappa_r` collocated). Chris decided in step 4 that it joins
the other two as `MetricStencil::Split`.

### B.4 What each side holds

- Primal cochains: cell integrals.
- `star b = P^{-T} M b`: integrals over the dual cells, to the order.
- `M b`: the same dual form in the basis biorthogonal to `P`, the
  norm-weighted values of the `Sbp` variant. `star_reduction` (the point
  reduction `S^T Hc`) is `P^T` applied to a dual cochain of degree 0.

### B.5 Walls

Along a bounded axis the two deconvolutions become the two reconstructions
of the staggered SBP operators, `Dc = S d` (primal edges to the points:
the wall point, the centres, the other wall point) and `Dn = S~ d~` (dual
edges, half cells included, to the nodes), with the diagonal norms `Hc`
and `Hn` in the quadrature:

    M = G^T (H T) G ,   G = product over A of S_a ,
    H = product over A of Hc_a times product over A^c of Hn_a ,
    star = (product over A^c of S~_a^{-1})  T  G ,    P^T = G^T H (product over A^c of S~_a) .

- `S` is tall: its wall rows give the values of the result at the wall
  points, which are the extended dual boundary cells. So the star of a
  primal form produces the natural boundary data of its result (E.4).
- `S~` is square (one dual edge per node) and banded; in the 1D study its
  condition number is 2.8.
- The wall rows are of order 2 at order 4 and of order 3 at order 6: both
  grids hold cell integrals at that order next to a wall and at the full
  order inside.
- The cross terms need wall rows for the interpolation between vertices
  and points. On a bounded axis `T` is symmetric in the norm `H` only if
  the two directions are adjoint in the norms, `Hc Ixc = (Hn Icx)^T` (the
  condition of O'Reilly and Petersson). The two norms agree as quadratures
  to degree `2p - 1` only, so both directions are exact at walls to degree
  `p - 1` (1 at order 4, 2 at order 6): error order `p`, like the wall
  rows of `S` and `S~`.
- The free parameters of those rows are fixed by one rule (step 1): the
  block has norm 1 from the vertex norm to the point norm,
  `|Hc^{1/2} Ixc Hn^{-1/2}| = 1`, the least possible value and that of the
  interior stencil. Blocks chosen for a small next-degree residual instead
  had large entries and cost `Averaged` its positivity at walls on mild
  maps.

## C. What the study measured

`tools/studies/cross-paired-collocation/`, NumPy only.

1. **1D periodic map** (`star1d.py`, `x = s + 0.5 sin(2 pi s)/(2 pi)`,
   N = 16 to 256): both stars against true dual cochains at rate 4.00;
   Poisson 4.00; `P^T S` symmetric to round-off; `P0 d^T = d^T P1` to
   round-off; asymmetry in the cell-by-cell pairing O(h^2), as the limit of
   second order requires. For comparison the symmetric part of the sparse
   reduction star is second order.
2. **2D periodic map** (`star2d.py`; shear 0.5, distortion 0.25, grid
   lines down to 41 degrees apart, `det J` from 0.55 to 1.55), 1-forms,
   N = 16 to 128:

   | | N = 16 | 32 | 64 | 128 | rate |
   |---|---|---|---|---|---|
   | star against true dual cochains, `Averaged` | 3.8e-3 | 2.7e-4 | 1.7e-5 | 1.1e-6 | 3.99 |
   | the same, `Collocated` | 8.6e-3 | 6.2e-4 | 4.0e-5 | 2.5e-6 | 3.99 |
   | Poisson for 0-forms, `Averaged` | 1.1e-2 | 8.2e-4 | 5.4e-5 | 3.4e-6 | 3.99 |
   | Poisson for 0-forms, `Collocated` | 1.0e-2 | 7.2e-4 | 4.5e-5 | 2.9e-6 | 3.98 |
   | order 2 (metric-averaged type), Poisson | 6.6e-2 | 2.0e-2 | 5.2e-3 | 1.3e-3 | 1.97 |

   Maxwell eigenvalues (`curl^T M2 curl e = lambda M1 e`, first 8 nonzero,
   N = 8 to 32): rates 3.94 (`Averaged`) and 3.97 (`Collocated`), errors
   2.2e-4 and 9.3e-5 at N = 32 against 1.2e-2 at order 2.
3. **Positivity** (2D, N = 24, 14 maps up to grid lines 3.6 degrees apart
   and distortions at 4 and 2 cells per wavelength): `T` positive definite
   in every case for both forms. `Averaged` came closest to zero, 0.0045
   against 0.022 for the smallest eigenvalue of `kappa`, on a rough map
   with grid lines 4.5 degrees apart; `Collocated` had 0.054 there.
4. **Sparse average instead of `D^{-1}`** (`[1, 22, 1]/24`): still order
   4, symmetric in `P` only up to 5.8e-8 at N = 128. Not exact, so not
   offered (E.2).
5. **Uniform affine grids:** the star is exactly symmetric in the
   cell-by-cell pairing as well (round-off).
6. **1D walls** (`walls1d.py`, the 3 x 4 block of the first SBP study, map
   `x = (e^{1.2 s} - 1)/(e^{1.2} - 1)`, N = 32 to 512): `K1 S` and
   `S~^{-1} K0` against true dual cochains at rate 2 in the wall rows and 4
   inside; Poisson at rate 3.0 with Dirichlet and with Neumann data
   (1.3e-7 at N = 512).

Step 1 (`periodic.py`, `walls.py`, `polynomial.py` on the generator's
tables; `FINDINGS.md` section 6 has the tables):

7. **Order 6 and every degree, periodic:** 2D star of 1-forms 5.97
   (1.1e-8 at N = 128), 2-forms 5.98, 0-form problem 5.99 (5.1e-10). 3D
   map with grid lines down to 49 degrees: stars of all four degrees at
   3.84 to 3.90 and 5.65 to 5.79 at N = 32 to 48 (still rising), 0-form
   problem 3.94 / 5.79, curl curl + mass for 1-forms 3.82 / 5.72 (4.3e-3
   and 2.0e-4 at N = 32 against 0.17 at order 2). Symmetric in `P` to
   round-off everywhere.
8. **Materials:** a smooth scalar and a constant full tensor keep the
   order in 2D (4.00 / 5.98) and 3D (3.9 / 5.7 at N = 32).
9. **Positivity in 3D** (N = 8, 13 maps): `Collocated` positive on all.
   `Averaged` positive on moderate maps and indefinite on strongly skewed
   coarse ones (17 degrees: order 6 negative; 11 degrees: both orders;
   with a distortion at 4 cells per wavelength from 18 degrees on).
10. **Stiffness** (spectral radius times `h^2`, order 4, 3D Cartesian):
    0-form Laplacian 16.3 (`Averaged`) and 5.4 (`Collocated`) against 12
    at order 2; curl curl 16.3 for both; `cond(M1)` 1.36 and 3.11. In 2D
    `Collocated` doubles the curl curl stiffness (21.8 against 10.9). Its
    errors for 0-form problems are 3 to 5 times those of `Averaged`.
11. **Pairing solves:** periodic, the polynomial reaches round-off at
    degree 10 (order 4) and 12 (order 6). Bounded, `S~` has condition
    numbers 2.65 to 4.18 and bands 4 to 8 on the four tables, and a
    Chebyshev iteration converges to 1e-14 in 22 to 30 iterations,
    independent of N, also on the one table whose spectrum is not real.
12. **Walls with cross terms** (2D at 66 degrees, 3D; both layouts, both
    orders, both stencils): star rows next to a wall 2 / 3, inside 4 / 6;
    0-form problems with Dirichlet and Neumann data 2.7 to 3.3 (4/2) and
    3.7 to 4.1 (6/3) in 1D, 2D and 3D; dual-hosted 0-forms in 1D with
    ordinary de Rham data 3.1 / 3.9. The `UniformDual` tables have errors
    5 to 10 times (4/2) and 20 to 30 times (6/3) those of `UniformPrimal`.
13. **1-form problems at walls** (curl curl + mass, 2D, tangential data
    nonzero at the walls): max norm 2 (4/2) and 3 (6/3), root mean square
    2.4 and 3.5. The error is a layer at the walls with the amplitude of
    the wall rows. This is the open `Sbp` item of `TODO.md`; the scheme
    inherits it.
14. **Nested forms:** the nested codifferential with the forward star's
    wall rows as natural data equals `M0^{-1} d^T M1` at interior vertices
    to round-off and differs at wall vertices by the boundary flux term.
    The weak boundary term is exact:
    `P_0^T d~ F + d^T P_1^T F = sum_a (B_a^T (x) prod_{b != a} Hn_b S~_b) F_a`.
    Overriding the wall rows by Neumann data gives `d^T M1' d` with the
    wall-point weights dropped: rates 2.8 to 3.6, and not symmetric when
    there are cross terms.
15. **Polynomial geometries:** degree 1 caps the star at order 2 with any
    metric source (`grid_jacobian()` differences a piecewise-linear map,
    and straight-sided cells are second-order themselves); degrees 2 to 5
    through `grid_jacobian()` give the rates of the analytic map (3.98 /
    5.97); element Jacobians do not (degree 3 at order 6: 3.1).

Not measured: MPI, bundle-valued forms, tensor materials at walls, the
boundary star, piecewise-constant materials.

## D. Where it sits next to the other high-order stars

| | `HighOrder` `Full` | `HighOrder` `Sbp` | MGD `CrossPaired` | this star |
|---|---|---|---|---|
| Geometries | rectilinear | rectilinear, orthogonal maps | all | all |
| Construction | reduction | mass by quadrature | projection, exact integrals | projection, quadrature |
| Symmetric in | cell pairing | cell pairing | cross pairing of the bases | cross pairing `P` of the deconvolutions |
| Positive definite | yes | yes | yes | `Collocated` always, `Averaged` checked |
| Dual side holds | cell integrals | norm-weighted values | cell integrals | cell integrals |
| Order in rows next to a wall | 1, or 2 on shifted layouts | 2 / 3 | 4 / about 4 to 6 | 2 / 3 |
| Poisson on bounded grids | 2 or 3 | 3 / 4 | 4 / 6 | 3 / 4 (measured in 1D to 3D) |
| 1-form problems on bounded grids | | 2 / 3 | | 2 / 3 |
| Materials | no | no | yes | yes |
| Mass matrix row, 3D 1-forms on a map, order 4 | n/a | n/a | about 735 | 77 (`Averaged`) |
| Pairing | identity | identity | banded, condition number about 2 | `D`, symbol in `[1, 7/6]` per axis |
| `star_0` mass | diagonal | diagonal | banded | diagonal |

On a rectilinear grid and on an orthogonal map the mass matrix of this
star is the `Sbp` star (a regression test, H.2), so `Sbp` gains a reading
with cell integrals on the dual side, and through this scheme a version
for maps that are not orthogonal and a material version.

## E. The star

### E.1 Options and API (decided, J.1 to J.3)

```cpp
enum class HodgeScheme { ..., Collocation };
enum class CollocationVariant { CrossPaired, Mass };
enum class MetricStencil { Averaged, Collocated };
struct HodgeOptions {
    ...
    CollocationVariant collocation_variant = CollocationVariant::CrossPaired;
    MetricStencil metric_stencil = MetricStencil::Averaged;
    static HodgeOptions collocation(int order = 4,
                                    CollocationVariant variant = CollocationVariant::CrossPaired,
                                    MetricStencil stencil = MetricStencil::Averaged);
};
```

- `order` 4 or 6 (`effective_order()` default 4); 2 throws `TypeError` and
  points to `MetricAveraged` (J.7).
- `CrossPaired` (default): the star between cell integrals of B.2.
  `Mass`: the star `D M`, whose range side holds norm-weighted values; on
  rectilinear grids and orthogonal maps the `Sbp` star.
- `HodgeStar::mass()` gives `D M` for both variants and
  `HodgeStar::cross_pairing()` gives `P` for `CrossPaired`, as for the MGD
  star. `CrossPairing::create(space, HodgeOptions)` is added next to the
  existing `(space, order)` overload, which stays the MGD pairing (J.11).
- `sparse_from`: `Primal` only; `Dual` throws (J.6).
- Python mirrors of all of it.

### E.2 Directions and solves

| Variant | Primal to dual | Dual to primal |
|---|---|---|
| `CrossPaired` | `A_{A^c} T G`: one sparse product, then a 1D pairing solve along each of the `n - k` axes of the dual cell | `M^{-1} P^T`: one sparse product, then CG with `M` |
| `Mass` | `D M`, sparse | `M^{-1} D`, CG |

- **Pairing solves on periodic axes:** a fixed-degree Chebyshev polynomial
  in `D` on the known interval of its symbol, applied matrix free (J.4).
  The star is then exactly linear, the same polynomial serves the
  transpose, and the pairing in which the star is exactly symmetric is
  `G (x) q(D)^{-1}` with `q` that polynomial, equal to `P` to round-off at
  degree 10 (order 4) and 12 (order 6).
- **Pairing solves on bounded axes:** `S~` is banded and not symmetric
  next to the walls. Step 1 measured that a fixed Chebyshev polynomial in
  `S~` on the interval of its spectrum converges with the wall rows, to
  1e-14 in 22 to 30 terms on the four tables, independent of N. So bounded
  axes use the same matrix-free polynomial as periodic ones (interval and
  degree per table from the generator), which keeps the star exactly
  linear and needs no pencil solves across ranks. A banded LU along
  pencils (bands 4 to 8) is the fast path of the last step, shared with
  the tensor-product solves of the MGD plan.
- **CG with `M`:** Jacobi by default, the assembled-`M` ILU that `Sbp`
  uses when Jacobi stalls (3D, order 6).
- `assemble()`: the `Mass` star assembles. The `CrossPaired` star throws
  in both directions, like the MGD one; block and mixed formulations use
  `mass()` and `cross_pairing()`.
- The sparse-average form (C.4) is not offered: it is not exactly
  symmetric in any pairing.

### E.3 Degrees, layouts, sizes

- Every degree `k = 0..n` in 1 to 3 dimensions, both grid mappings, both
  orientations, bundle-valued forms componentwise, the 2D
  1-form/`(n-1)`-form readings as for the metric-averaged star.
- Periodic axes, and bounded axes with the `UniformPrimal` or
  `UniformDual` layout; the shifted layouts throw, as for `Sbp`.
- Minimum cells per bounded axis: 10 (`UniformPrimal` and `UniformDual`
  at order 4), 14 (`UniformPrimal` order 6), 18 (`UniformDual` order 6),
  the same as `Sbp`; the interpolation wall rows fit inside them (widest:
  10 rows by 13 columns on `UniformDual` order 6). Assembled matrices use
  global COO indices, so only the matrix-free kernels of the last step
  need wide ghost layers.

### E.4 Walls and natural data

- The primal-sourced mass matrix reads no boundary data.
- **Forward (`CrossPaired`, primal to dual):** the wall rows of `G` are the
  values of the result on the extended dual boundary cells. Decided
  (J.12): the star writes them as the natural data of its result, so that
  `d~` of the result is right next to the walls and the nested
  codifferential equals `M^{-1} d^T M` there too. (The MGD cross-paired
  star needs these data as input instead, and its nested Dirichlet problem
  is first order without them.)
- **Inverse (dual to primal):** reads the natural data of its argument
  through the wall columns of `P^T`, affine, as the MGD star does.
- Natural and essential data on the dual side are ordinary de Rham data
  (cell integrals), not norm-weighted values. The `TODO.md` item on
  `NaturalCondition::value` with `Sbp` does not arise for `CrossPaired`.
- **Natural data of problems** enter through the weak form: `d^T M d` with
  the exact boundary term of C.14 on the right-hand side, which is
  symmetric. Overriding the wall rows of the forward star by the data (the
  nested form) converges at the same rates but is not symmetric when there
  are cross terms (C.14), so the docs point to the weak form.
- 1-form problems with nonzero wall data converge at the order of the wall
  rows (2 / 3), 0-form problems one order higher (C.12, C.13).

### E.5 Geometries

- `RectilinearGeometry` (uniform layouts) and every `GridMappedGeometry`
  with reference-centre dual vertices. Barycentric dual vertices throw
  `TypeError`: the dual cells must be the images of the reference dual
  boxes.
- The metric is read through `grid_jacobian()`: element Jacobians jump at
  exactly the points where this star reads the metric and lose the order
  (C.15). Measured in step 1: polynomial geometries of degree 2 and above
  keep orders 4 and 6; **degree 1 gives order 2**, whatever the metric
  source, because its cells are second-order approximations. The star
  builds there with that cap documented, as for the MGD stars.
- Orthogonal maps: `Averaged` has a diagonal `T` and needs no positivity
  check, and its mass matrix is the `Sbp` star of those maps (`S^T D S`
  with the Lamé coefficients in `D`), so the assembly of F.2 generalizes
  `HighOrderStar::build_sbp_metric` from a diagonal `T` to the point
  stencil with cross blocks. Stretched (separable) maps reduce to a tensor
  product of 1D factors with metric weights.

### E.6 Materials

- A scalar multiplies `kappa` at the points; diagonal and full tensors act
  on the proxies as in the metric-averaged star (`J^{-1} K J^{-T} det J`
  on 1-form proxies, `J^T K J / det J` on fluxes), using the per-point
  `K[A][B]` table of the Galerkin kernel.
- The inverse direction solves with `M` and, as for every scheme of the
  library, a star built from the dual-hosted space with the material `w`
  inverts the primal-hosted star of `1/w` (`Material::reciprocal()`), so
  `star_{1/w} star_w = +-1` exactly.
- Smooth materials keep the order. Piecewise-constant materials are read
  as the mean of the cells that meet at a point and limit the order, as
  for every high-order star.

## F. Implementation

### F.1 Tables

`tools/generate_sbp_star.py` already emits `S`, `Hc`, `Hn` and
`A = S^T Hc S`. It gains, per layout and order:

- `S~` (wall rows and interior row), from `Dn = Hn^{-1} (B - Q)^T`;
- the wall rows of the two interpolations (vertices to points and back),
  by the rule of B.5: the least weighted-norm solution of the accuracy
  conditions on the SBP block, grown by a row and a column until the norm
  is 1 (no growth on three tables, two on `UniformDual` order 6);
- the minimum number of cells.

Built in step 1: `python3 tools/generate_sbp_star.py --collocation-walls`
prints these as a C++ fragment (`<layout>_<order>_dual`, `_to_points`,
`_to_vertices` and their interior rows), and the report mode prints their
sizes, norm and condition numbers. `--cpp` still reproduces the committed
`hodge_sbp_tables.hpp` exactly. Built in step 2: `--collocation` prints
`src/stag/collocation_tables.hpp`, the periodic rows (the deconvolution and
the midpoint interpolation of each order, the interval of the symbol of `D`
and the number of Chebyshev terms, 12 and 13). Step 3 adds the wall rows
there, with the Chebyshev interval and degree per wall table (measured in
`walls.py`), and `--collocation-walls` is gone (`--collocation` prints
everything). The interior rows are the stencils of B.1 and B.3.

### F.2 Assembly

A new `src/stag/collocation.*`, with the loop structure and index
handling of `metric_averaged.cpp` and the global COO helper
(`global_index.hpp`):

- `R = T G` (sparse, rows at the points of each component, wall points
  included) and `M = G^T H R`, from per-axis table rows and the point
  values of `kappa` (`grid_jacobian`, `minor_det`, material table);
- `P^T = G^T H (x) S~` and the per-axis factors `S~` for the solves;
- the positivity check of `Averaged` on the scaled `M` (the existing
  diagonal-dominance test, then the Lanczos estimate).

### F.3 Operators

- `HodgeStar` with `HodgeScheme::Collocation`: four modes (two variants,
  two directions) as compositions of the assembled pieces and the pairing
  solves; `apply_transpose` composes the transposes (the polynomial is
  its own transpose; the banded LU has a transposed solve).
- `CrossPairing` and `InnerProduct` as for the MGD cross-paired star,
  reading the scheme from the options.
- `codifferential()` and `hodge_laplacian()` with this scheme: built as
  `M_{k-1}^{-1} d^T M_k` (J.12), which is the nested form exactly and has
  one solve, none for 1-forms.

### F.4 Cost

Entries per row of `M` in the interior, order 4 (order 6 in brackets),
`Averaged`, on a non-orthogonal map:

| | 2D | 3D |
|---|---|---|
| `k = 0` | 1 | 1 |
| `k = 1` | 41 | 77 (209) |
| `k = 2` | 25 | 385 |
| `k = 3` | | 125 |

On orthogonal maps and rectilinear grids only the diagonal blocks remain
(5, 25, 125). `Collocated` is several times wider in the middle degrees
(2D 1-forms: 113). The forward `CrossPaired` star applies `R` (2D
1-forms: 27 entries per row) and the 1D solves, and never needs `M`.

### F.5 Fast paths (last step)

Fused matrix-free Kokkos kernels for `R`, `M` and their transposes (the
`TODO.md` item on the factored `Sbp` kernel is the rectilinear case),
several polynomial sweeps per ghost exchange, and the distributed pencil
solves shared with the MGD plan.

## G. Everything else

1. **Boundary star:** the codimension-1 version on boundary faces, with
   the surface metric, so natural data convert at the same order.
2. **Interior product, Lie derivative, `ProxyReconstruction`:** unchanged;
   with `CrossPaired` both sides hold cell integrals, so they keep their
   order on dual-hosted forms.
3. **Solvers:** the documented route for problems with essential data is
   the block form with `mass()` and `cross_pairing()`, as for the MGD
   star; step 3 measures the nested form with the natural data of E.4.
4. **`Sbp`:** stays as it is, on rectilinear grids and orthogonal maps.
   Its docs gain the cross-paired reading and a pointer to this scheme for
   materials and for maps that are not orthogonal; the theory page's
   statement that the off-diagonal metric terms rule the construction out
   there is replaced by this scheme and its two metric stencils.
5. **High-order stars on general orthogonal maps:** this scheme is their
   form with cell integrals on both grids (J.9); the `Sbp` star stays as
   the mass form, equal to the `Mass` variant here.
6. **Uniform affine grids:** the sparse-average form is exactly symmetric
   in the cell pairing there (C.5). Recorded in `TODO.md` as a possible
   later special case, not planned.
7. **Checkpointing:** nothing to store. **DMPlex:** out of scope
   (tensor-product construction).

## H. Tests

Dimensions 1 to 3, both grid mappings, both orientations, periodic and
bounded axes, 1, 2 and 4 ranks, grids that hold the stencil width per rank.

1. **Tables:** accuracy conditions of `S`, `S~` and the interpolation wall
   rows; the SBP identity `Hc Dc + (Hn Dn)^T = B`; positivity of the norms.
2. **`Sbp` regression:** on rectilinear grids and on orthogonal maps (the
   annulus and shell of `tests/test_orthogonal_high_order.cpp`) the `Mass`
   variant equals `HighOrderVariant::Sbp` to round-off, orders 4 and 6,
   both layouts.
3. **Identities:** `P^T star = D M`, symmetric positive definite up to the
   signs; `P_k^T d~ = +- d^T P_{k+1}^T`; `star star = +-1`; the nested
   codifferential equals `M^{-1} d^T M`; apply / transpose / assemble
   agreement; `CrossPaired` `assemble()` throws; capability contract
   (`tests/test_contract.cpp`).
4. **Uniform affine grid:** the star is symmetric in the cell-by-cell
   pairing; on an orthogonal map `Averaged` builds without the check and
   has no cross blocks.
5. **Positivity:** `Collocated` builds on a strongly sheared, rough map
   where the `Averaged` check refuses (a 3D map of C.9 is one).
6. **Convergence:** star of the de Rham map against the de Rham map of
   the continuum star on the other complex, both directions; Poisson and
   the Hodge Laplacian of 1-forms, primal- and dual-hosted, essential and
   natural data; Maxwell eigenvalues in 2D; the maps of
   `tests/mapped_common.hpp` (analytic and CG 3 through `grid_jacobian`
   at the order, CG 1 at order 2). Expected on bounded grids: 0-form
   problems 3 / 4, 1-form problems 2 / 3. Rates recorded in the docs.
7. **Materials:** a constant tensor reproduces a linear change of
   variables; a smooth material keeps the order.
8. **Python:** mirrors, both variants, one convergence check.
9. **Runtime:** identities on small grids in CTest, 1D and 2D rates in
   CTest, 3D rate tables in the convergence executable (as decided for the
   MGD plan).

## I. Documentation and order of work

Documentation as `AGENTS.md` asks, in each step's pull request:
`linear-operators.rst` (a section for the scheme: construction, the two
variants, the two metric stencils, walls, measured rates, the table of D),
`pairings.rst` (the cross pairing of the deconvolutions, the inner
product), `boundary-conditions.rst` (natural data of results),
`solvers.rst`, the theory page (a section and a table row; the
summation-by-parts paragraph gains the cross-paired reading), a figure of
the staggered points and stencils in `make_figures.py`, README, `TODO.md`,
`testing.rst`, `architecture.rst`, `AGENTS.md` layout table.

Each step is its own pull request on a new branch, started on Chris's go:

1. **Study and tables (offline, no library code). Done.** In
   `tools/studies/cross-paired-collocation/`: 3D and 2-forms; order 6;
   the library's stiffness-optimized tables on both uniform layouts
   (`S~`, its conditioning, polynomial solves); interpolation wall rows
   and 2D/3D walls with cross terms; the nested form with essential and
   natural data; positivity in 3D; `grid_jacobian` on polynomial
   geometries; materials. The generator prints the new table rows (the
   header changes land with steps 2 and 3). Results in C.7 to C.15.
2. **The star on periodic axes. Done.** Scheme, options and Python;
   assembly of `M` and `P`; both variants and directions with the
   polynomial pairing solve; `Averaged` with its check; scalar materials;
   rectilinear and mapped geometries; `mass()`, `cross_pairing()`,
   `CrossPairing`, `InnerProduct`, `codifferential`, `hodge_laplacian`;
   H.2 to H.6 on periodic grids; docs. Bounded axes throw. As built:
   - `src/stag/collocation.*` assembles `G` and `H T` in global COO
     indices and forms `M = G^T (H T) G` with `MatPtAP`; `R = T G` is not
     kept. The forward cross-paired star applies `s M` and then the
     polynomial `q(P)` (`src/operators/collocation_pairing.hpp`, `StencilOp`
     sweeps, one ghost exchange per term), which equals the `R` path of E.2
     to round-off on periodic axes; the `R` kernels are the fast path of
     step 5. `P` is `prod_a D_a` on every stratum.
   - `codifferential()` and `hodge_laplacian()` use the `Mass` stars on
     primal-hosted forms (J.12) and nest the stars of the variant on
     dual-hosted ones.
   - The positivity check is the one of the metric-averaged star, shared
     (`check_positivity`). A wavy shear of slope up to `2 pi a` builds at
     `a = 0.3` and is refused from 0.8 to 1 in 2D and 0.4 in 3D (8 cells).
   - Measured on the skewed periodic map (CTest, max norm): star against
     the de Rham map 3.85 to 3.98 and 5.76 to 5.94 (1D, 2D), 3.55 to 3.93
     in 3D at order 4 over 12 to 24 cells; CG 3 the same, CG 1 order 2;
     Hodge Laplacian and `(L + 1) u = f` of every degree on both complexes
     3.4 to 4.0 and 5.5 to 5.9; the `Mass` variant the same on
     primal-hosted forms and 2 on dual-hosted ones (read as cell
     integrals); Maxwell eigenvalues in 2D 3.89, 3.98 and 5.80, 5.95.
   - Entries per row of `M` are those of F.4 (measured), with 109 for 2D
     1-forms and 1881 for 3D 2-forms at order 6.
   - Not run in CTest: 3D at order 6.
3. **Walls. Done.** Both uniform layouts: wall rows of `S`, `S~`, `I`, the
   norms, natural data of results and arguments (E.4), pairing solves on
   bounded axes; H.1 and the bounded cases of H.2 to H.6;
   `boundary-conditions.rst`. As built:
   - One path for periodic and bounded axes (the step-2 periodic code is
     replaced): every piece is assembled in global COO indices on an
     extended point space `E` (the points of `S` with the walls along the
     axes of a component, vertices along the others; a wall point belongs
     to the rank of the clamped cell): `G`, `T`, `H T`, `M = MatPtAP`, the
     forward `R = T G`, `S~` per dual axis and stratum. The forward star
     applies `R` and then the Chebyshev polynomial of `S~` (J.4) per dual
     axis on stratum sub-vectors; interior points go to the dual cochain,
     wall points to the natural data of the result. `P^T = G^T H S~`; its
     columns at wall points read the natural data (`GalerkinBoundary`).
   - Corners: the point grid of a component spanning two or more bounded
     axes has points on the edges and corners of the box, which have no
     boundary dual cell. The forward star writes them into the cells of
     the local vector beyond those walls (the box stencil holds them) and
     the pairing reads them, so `star star = +-1` from the primal side and
     the symmetry in the pairing are exact for every degree (an
     extrapolation in `P^T` instead left 2D 2-forms off by 1e-2 to 5).
     `Form::set_boundary_values(region, omega, kind, options)` fills them
     for the collocation options (`Geometry::de_rham_boundary_corners`);
     with the corner values derived from the faces (as every dual form
     gets them since the cup-product work) the order-6 star of 2D dual
     0-forms drops to 2.2 to 2.5; the
     values the star writes are marked as data of their own
     (`FormBoundaryWriter::mark_with_corners`), so copies keep them.
   - From the dual side the star is a left inverse only (the dual cochain
     with its data has one value per wall point more than the range of the
     forward star); the pairing sees `star star b~ = +- b~`.
   - Tables: the wall blocks of the two ends must not overlap, so
     `UniformDual` order 6 needs 19 cells (10, 14, 10 for the others);
     Chebyshev terms for `S~`: 26, 27 (`UniformPrimal` 4, 6), 25, 34
     (`UniformDual`).
   - Measured (perturbed unit square, max norm): star in both directions
     1.87 to 2.40 (order 4) and 2.38 to 3.18 (order 6), its natural data
     2.15 to 3.14; Neumann `(L + 1) u = f` in 2D 2.93, 3.02 / 3.74, 4.05 for
     0-forms and 1.95, 1.96 / 2.79, 3.04 for 1-forms; in 1D order 4 gives 4
     and 3, as order 6.
   - The nested codifferential differs from `M^{-1} d^T M` by a boundary
     term in the natural data the star writes; `codifferential()` keeps the
     weak form (J.12).
4. **`Collocated` stencil and tensor materials** (H.5, H.7), with the
   `'split'` form of B.3 measured next to it at walls and in 3D. **Done.**
   As built:
   - `MetricStencil::Collocated` and `MetricStencil::Split` (Chris: Split
     joins as a third stencil). Each row of `T` is assembled from the rows
     of the interpolations, using that they are adjoint in the norms
     (`H_A I_AB = (H_B I_BA)^T`), so `H T` equals
     `(1/m) sum_A E_A^T H_A kappa E_A` exactly; Split puts `s_A / m` at the
     own points and collocates `kappa_r = kappa - diag(s)/m`. Both run on
     every geometry with two or more components (their diagonal blocks are
     interpolated too, so they are not the `Sbp` star on rectilinear grids).
     No positivity check; the `Averaged` error message points to them.
   - Tensor materials on the proxies of the metric-averaged star (the
     `kappa` of `metric_averaged.cpp` is shared as `metric_kappa()`; the
     proxy rule as `material_proxy()`); a full tensor turns on the cross
     terms on every geometry, a diagonal one on an orthogonal map acts along
     the grid lines. Piecewise-constant tensors average the matrices of the
     cells meeting at a point.
   - Measured (`tests/test_collocation_metric.cpp`, 2D 1-forms, both
     directions; errors at the finer grid): periodic order 4 Averaged
     1.4-1.7e-4, Collocated 2.7-2.8e-4, Split 1.6-1.8e-4, rates 3.85-3.93;
     order 6 7.9-8.1e-7, 1.1-1.2e-6, 6.8-7.1e-7, rates 5.76-5.88; walls
     order 4 rates 1.71-2.18 and order 6 2.83-3.11, the three close. 3D
     (12 to 24 cells, `DISABLED_Rates3D`): order 4 1-forms 4.9e-4, 1.0e-3,
     7.6e-4 (rates 3.77-3.83), 2-forms 3.56-3.74; order 6 1-forms 5.30,
     5.50, 5.49 (5.1e-5, 8.3e-5, 6.7e-5); walls order 4 1.73-2.17. On the strong shear where `Averaged` is refused,
     the scaled mass matrices of the other two have smallest eigenvalues
     9e-3 (2D) and 8e-4 (3D). A smooth full tensor keeps the order (3.61 to
     3.85 at 16 to 32 cells, 5.72 to 5.93 at 32 to 64).
5. **Boundary star, fast paths, wrap-up.** G.1, F.5, the theory page and
   comparison tables, the `Sbp` docs (G.4), `TODO.md`; delete this file.
   Split in two pull requests. **5a, boundary star and docs: done.** As
   built: `collocation_face_mass` (`src/stag/collocation.cpp`) builds each
   boundary face as an `(n-1)`-dimensional grid (all ranks; the face is
   small), `κ` from the surface metric at the staggered points through
   `grid_jacobian`, and `M_F = G_F^T H_F T_F G_F` with the three stencils;
   `boundary_mass` sums the faces. Mass form for both variants: the
   cross-paired face star has values at the ends of a bounded face (box
   edges and corners) that boundary form spaces cannot hold; Chris
   decided on 2026-12-11 to ship the mass form only. Measured: equal to the `Sbp` boundary star without cross terms
   to 1e-12; perimeter and boundary energy on curved sides 4.4 to 6.8.
   Next to the MGD cross-paired star (2D 1-forms, 32 cells): errors 25 to
   40 percent larger, build 2 to 3 times faster with `Averaged`.
   **5b, fast paths (F.5): done.** As built: `M = G^T (H T) G` and
   `R = T G` are applied as sparse products of Kokkos matrices and never
   assembled (`mass()` builds `M` on request); the diagonal of `M` comes
   from the factors (Jacobi for the CG solves of the dual-sourced stars);
   the positivity check of `Averaged` bounds the scaled row sums by
   `|G|^T |H T| |G|` and otherwise runs Lanczos on the product; a cache
   of live operators lets a star, its Mass star and its inverse share the
   pieces. 3D 2-forms at order 6 on a wavy map: build 146 s to 1.8 s,
   inverse apply 3.0 s to 0.10 s. Not done, in `TODO.md`: the Chebyshev
   terms as sweeps along grid lines with several terms per exchange and
   the distributed pencil exchanges (after the MGD distributed tensor
   solves), and a tensor-product preconditioner for the solves with `M`.
   Kept in `plans/` at Chris's request instead of deleted.

Steps 3 and 4 are independent of each other once step 2 is in.

## J. Decisions

Chris decided these in his review of this plan on 2026-12-09. Each took the
recommended option; the sections above describe them.

1. **Name and place:** a new `HodgeScheme::Collocation` (not an `order` on
   `MetricAveraged`, whose order-2 star samples the metric differently, and
   not a mapped-grid `HighOrder`, a reduction star in its other variants).
2. **Variants:** `CrossPaired` is the default and `Mass` is selectable. On
   a mapped grid `Mass` is the summation-by-parts star that was ruled out
   as a star on 2026-12-08; its docs say what its dual side holds.
3. **Metric stencil:** `Averaged` by default with the positivity check,
   `Collocated` as the option its error message points to.
4. **Pairing solve on periodic axes:** a fixed-degree polynomial in `D`,
   exact to round-off, matrix free and exactly linear (not a Krylov solve
   to the `inverse_solver` tolerance).
5. **Walls:** the 4/2 and 6/3 summation-by-parts closures of the existing
   tables on the two uniform layouts: cell integrals of order 2 or 3 in
   the rows next to a wall, Poisson of order 3 or 4. Full order at walls
   stays with the MGD stars.
6. **Metric side:** primal only; `sparse_from` `Dual` throws, as for `Sbp`.
7. **Orders:** 4 and 6 only; order 2 throws and points to `MetricAveraged`.
8. **Polynomial geometries:** the metric comes from `grid_jacobian()`, with
   the measured cap documented. Step 1 measured it: none at degree 2 and
   above on the grids tested; order 2 on degree-1 geometries (E.5).
9. **Orthogonal maps:** this scheme is the high-order star on general
   orthogonal maps. The `Sbp` star reached those maps in its mass form
   while this plan was in review (it is the `Mass` variant there, a
   regression test, H.2); `CrossPaired` adds the cell integrals on the
   dual side, and no tensor-product extension of `Pam` or `Full` is
   pursued.
10. **Materials:** scalar in step 2, tensors in step 4.
11. **`CrossPairing`:** `create(space, HodgeOptions)` is added;
    `create(space, order)` stays the MGD pairing.
12. **Natural data of results and the codifferential:** the forward star
    writes the natural data of its result from the wall rows, and
    `codifferential()` / `hodge_laplacian()` are built as `M^{-1} d^T M`.
    It is the first operator in the library that sets boundary values of
    its output.
13. **Test budget:** as for the MGD plan: identities everywhere on small
    grids, 1D and 2D rates in CTest, 3D tables in the convergence
    executable.

Open after steps 1 and 2, to be put to Chris in the step that needs them:

- **Bounded pairing solves (step 3):** decided by Chris: the fixed
  Chebyshev polynomial on bounded axes too (E.2).
- **A third metric stencil (step 4):** decided by Chris on 2026-12-10:
  the `'split'` form joins as `MetricStencil::Split`.
- **1-form problems at walls:** they converge at the order of the wall
  rows (2 / 3), as for `Sbp`. Accepted as the scheme's documented rate
  unless a fix is found for the `Sbp` item of `TODO.md`.
