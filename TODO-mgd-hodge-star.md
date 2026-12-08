# Plan: high-order Galerkin Hodge stars from the mimetic Galerkin difference basis

This file is a plan, not documentation. It describes what to change, how
the changes build on the code that will exist when the work starts, how
they are tested and documented, and the decisions made and questions
open for Chris (section J, each question with a suggested default). When the work is done this file is
deleted and the matching items of `TODO.md` are removed or narrowed.

Scope, as requested: a Galerkin Hodge star that uses the **mimetic
Galerkin difference (MGD) basis** in place of the lowest-order Whitney
basis. At the lowest order the two bases are the same, so the Whitney
basis of the existing `HodgeScheme::Galerkin` star is the order-2 member of
the family; orders 4 and 6 are new. The star keeps everything the Galerkin
star has now: both directions of each primal-dual pair with the user
choosing the sparse side (`HodgeOptions::sparse_from`), the Krylov
inverse, rectilinear and mapped geometries, scalar and tensor materials.

Three variants, as Chris decided on 2026-12-08 (section D): the **mass
matrix** of the MGD basis is the default (sparse, symmetric everywhere,
the Whitney star at order 2); **reconstruct and integrate** (reconstruct
with the MGD basis, integrate over the other grid's cells) keeps cell
integrals on both grids and a sparse direction, and is not symmetric at
walls or on curvilinear grids; the **cross-paired** star (one MGD basis
per complex, joined by a metric-free cross pairing) keeps cell integrals
on both grids and exact symmetry in that pairing, with a solve in each
direction.

Starting point: the work starts once `TODO-curvilinear-geometry.md` has
fully landed, so this plan assumes its eight steps are in (the three
low-order stars, curved boundary stars with full tensor materials, the
mixed-form solver route, extrusion on mapped grids). The shifted wall
layouts (`AxisLayout`) and their closures for `HodgeScheme::HighOrder` are
already in. It does not depend on anything else.

Contents

- A. What exists when the work starts
- B. The MGD basis
- C. What a 1D study measured
- D. The three variants
- E. The star
- F. Implementation
- G. Everything else
- H. Tests
- I. Documentation and order of work
- J. Decisions and open questions

---

## A. What exists when the work starts

- **Galerkin star** (`src/stag/galerkin.cpp`, curvilinear plan step 3):
  `(star a)_i = s_i sum_j (W_i, w W_j)_{L^2} a_j` with `W` the
  tensor-product Whitney forms of the source complex pulled back by the
  map, assembled once on the host with COO into `MATAIJKOKKOS`. The loop
  runs over source cells (primal n-cells, or dual n-cells split into
  pieces at the primal planes), evaluates the Whitney coefficient of each
  local face (`1/len` along spanned axes, `t` or `1 - t` across) at Gauss
  points, multiplies by the compound inverse metric (`minor_det`) or the
  tensor material proxy, and scatters into the rows the rank owns. The
  stored star is `D M` (pairing signs times the SPD mass matrix); the
  inverse direction is `M^-1 D` by CG with Jacobi, of the reciprocal
  material (`star_w^-1 = star_{1/w}`). In dual cells cut at a wall the
  Whitney functions of the extended boundary cells are merged into the
  inner ones (constant extension), so the star never reads boundary data.
- **Other stars:** `Diagonal`, the discrete geometric and metric-averaged
  stars (curvilinear steps 4 and 5), and `HighOrder` (PAM stencils of
  order 4 and 6 on rectilinear grids only, symmetric truncation at walls,
  4/2 and 6/2 closures on the shifted layouts). None of them is high order
  on curvilinear grids or high order at walls on the default layout;
  `TODO.md` lists "high-order Hodge stars on curvilinear grids" as the
  next project after the curvilinear plan. This plan is that project.
- **Geometry:** `RectilinearGeometry` with an `AxisLayout` per bounded
  axis (`UniformPrimal`, `UniformDual`, `ShiftedDual`, `ShiftedBoth`),
  `AnalyticGeometry` and `PolynomialGeometry` (CG coordinates of degree 1
  to 3) on a uniform reference grid, with reference-centre or barycentric
  dual vertices. `HodgeOptions` has `scheme`, `order` (2, 4, 6, used by
  `HighOrder` only, default 4), `variant`, `sparse_from`,
  `quadrature_points` and `inverse_solver`.

## B. The MGD basis

The construction below is my reading of "mimetic Galerkin difference":
Galerkin difference nodal functions with edge functions derived from them
so that the de Rham complex commutes. Question J.1 asks Chris to confirm
it, and for the reference the docs should cite.

### B.1 One dimension

Nodes `x_0 < x_1 < ... ` on one axis (the primal vertices for primal
sources, the dual vertices for dual sources), odd degree `p = 2m - 1`.

- **Nodal (0-form) functions** `phi_j`: the Galerkin difference cardinal
  functions of Banks and Hagstrom (JCP 313, 2016,
  doi:10.1016/j.jcp.2016.02.042). On the cell `[x_i, x_{i+1}]` a nodal
  field is the degree-`p` Lagrange interpolant through the `p + 1` nodes
  `i - m + 1, ..., i + m`. Next to a wall the stencil shifts inward so
  that it stays inside the domain; that is the same as extrapolating ghost
  values with degree `p`. Continuous, interpolating
  (`phi_j(x_i) = delta_ij`), reproduces polynomials of degree `p`,
  supported on `2m` cells.
- **Edge (1-form) functions** `e_j = - sum_{l <= j} phi_l'` (the edge
  functions of Gerritsma, also the histopolation basis of Bach et al.,
  arXiv:2511.20529): piecewise polynomials of degree `p - 1`, compactly
  supported (the `phi` sum to one), and histopolating:
  `int_{x_k}^{x_{k+1}} e_j = delta_jk`. Hence `d(sum a_j phi_j) =
  sum (a_{j+1} - a_j) e_j`: the derivative of the reconstruction is the
  reconstruction of the coboundary.
- **Lowest order** `p = 1`: `phi_j` are the hat functions and `e_j` the
  indicator of cell `j` divided by its length, the 1D Whitney forms.

### B.2 Tensor product, pullback, cochains

The `k`-form basis function of the cell spanning axes `A` at index `i` is
`W = prod_{a in A} e_{i_a}(xi_a) prod_{a not in A} phi_{i_a}(xi_a) dxi^A`
in reference coordinates, pulled back by the map exactly as the Whitney
forms are now (covariant Piola for 1-forms, contravariant for
`(n-1)`-forms, `1/det J` for `n`-forms). Consequences:

- The degrees of freedom of the reconstruction are exactly the cochains
  DecLib++ stores (integrals over primal or dual cells): the reconstruction
  of a de Rham map interpolates on 0-cells and histopolates on `k`-cells,
  and `d` of a reconstruction is the reconstruction of `d` of the cochain.
  So the MGD star with the existing `d` is a finite element exterior
  calculus discretization: `d^T M_k d` is the stiffness matrix of the
  conforming complex, the codifferential is its exact adjoint, and nothing
  else in the library changes.
- At `p = 1` every function is the existing Whitney function, so the
  order-2 mass matrix (D.1) is the current Galerkin star (to round-off;
  the wall rule of E.4 is the only place where a choice could make them
  differ).
- The mass matrix of any basis is a Gram matrix, so it is **symmetric
  positive definite whatever the wall treatment**: high order at walls
  needs no closure design (contrast with the SBP work on `HighOrder`).

## C. What a 1D study measured

Scripts in the project files (`mgd-study/`); none of this is library code.
Order = `p + 1`. Rates are max-norm rates over `N = 16` to 128 or 256.

**The basis and the mass matrices** (`mgd1d.py`, `layouts1d.py`)

| Check | p = 1 (order 2) | p = 3 (order 4) | p = 5 (order 6) |
|---|---|---|---|
| Matches Whitney | `M0 = h[1,4,1]/6`, `M1 = I/h` exactly | | |
| Half-bandwidth `M0` / `M1` | 1 / 0 | 3 / 2 | 5 / 4 |
| Condition number `M0`, periodic / bounded (`N`-independent) | 3.0 / 4.0 | 2.6 / 6.7 | 2.5 / 15.6 |
| Pairing `R(w)^T M R(u)` against `int u w` | 2 | 4 | 6 |
| Poisson, primal 0-forms, periodic (nodal error) | 2 | 6 | ~10 (round-off at N = 64) |
| Poisson, primal 0-forms, Dirichlet / Neumann | 2 / 2 | 4 / 4 | 6 / 6 |
| Same, `UniformDual` layout, Dirichlet | 2 | 4 | 6 |
| Same, smooth map, basis in reference coordinates | 2 | 4 | 6 |

**Mass-matrix star** (`dual1d.py`, `dual_primalsparse.py`,
`dual_primalsparse_star_data.py`)

| Check | p = 1 | p = 3 | p = 5 |
|---|---|---|---|
| `M R u` against the weighted integrals `int W_i u` (periodic) | 2 | 4 | 6 |
| `M0 R0 u` against dual-cell integrals / `M1 R1 u` against dual-vertex values | 2 / 2 | 2 / 2 | 2 / 2 |
| Dual-hosted Poisson, data = star of the primal de Rham map, error as weighted integrals | 2 | 4 | 6 |
| Same, data as point values at dual vertices | 2 | 2 | 2 |
| Dual-sourced direction, wall functions merged (now) / reading natural data | 2 / 2 | 2 / 4 | 2 / 6 |

**Reconstruct-and-integrate star** (`strong1d.py`, `strong_dual1d.py`)

| Check | p = 1 | p = 3 | p = 5 |
|---|---|---|---|
| Interior row, 1-forms to dual vertices (times `h`) | `1` | `[-1, 26, -1]/24` (PAM) | `[9, -116, 2134, -116, 9]/1920` (PAM) |
| Interior row, 0-forms to dual cells (over `h`) | `[1, 6, 1]/8` | `[-7, 44, 310, 44, -7]/384` | 7 points |
| Against dual-cell integrals / dual-vertex values, periodic | 2 / 2 | 4 / 4 | 6 / 6 |
| Same, bounded (worst cell, next to a wall) | 2 / 2 | 4 / 3.3 | 5.9 / 5.7 |
| Dual-sourced, bounded: to primal cells / primal vertices | 2 / 1 | 4 / 3 | 6 / 6 |
| Dual-sourced with inward stencils (no natural data read) | 2 | 4 | 6 |
| Matrix asymmetry, periodic / bounded | 0 / 0 | 0 / 0.26 | 0 / 0.39 |
| Symmetric part positive definite (bounded) | yes | yes | yes |
| Poisson, primal 0-forms, Dirichlet | 2 | 4 | 6 |
| Stiffness matrix asymmetry (bounded) | 0 | 0.07 | 0.36 |

**Cross-paired star** `b = P^{-T} D M a` (`derham_dual.py`,
`derham_poisson.py`)

| Check | p = 1 | p = 3 | p = 5 |
|---|---|---|---|
| Cross pairing `P` condition number (`N`-independent) | 2.0 | 1.7 to 2.3 | 1.7 to 3.5 |
| Commuting identity `P0^T d~ = -d^T P1^T` | round-off | round-off | round-off |
| 0-forms: star against dual-cell integrals, periodic | 4 | 8 | round-off by N = 32 |
| 1-forms: star against dual-vertex values, periodic | 2 | 6 | 10 |
| Same two, bounded (worst cell, next to a wall) | 1 / 2 | 2.9 / 2.9 | 6 / 6 |
| Same two, bounded, middle half of the domain | 4 / 2 | round-off by N = 128 / 6 | round-off by N = 64 |
| Symmetric in the cell-by-cell pairing (relative asymmetry, bounded) | yes | 0.26 | 0.37 |
| Symmetric in the cross pairing (`P^T star = D M`) | exactly | exactly | exactly |
| Dual-hosted Poisson, point-value data, result's wall data supplied | 2 | 4 | 6 |
| Same, result's wall data taken as zero | 2 | 2 | 2 |

**Why the asymmetry cannot be closed** (`symmetry_obstruction.py`). If a
symmetric `S` mapped primal cell integrals to dual cell integrals at order
`q`, then `B(v, u) = sum_i (int_{sigma_i} v)(int_{dual sigma_i} star u)`
would be symmetric in `u, v` to order `q`. `B` depends only on the cells:

| Grid | Asymmetry of `B` |
|---|---|
| Uniform, periodic | round-off |
| Uniform, walls | `O(h^2)` (a boundary term) |
| Smooth map, periodic | `O(h^2)` |

Findings that shape the plan:

1. The mass matrix is high order, sparse, symmetric positive definite
   everywhere and equal to Whitney at order 2. Its range side holds
   **basis-weighted integrals** `int W_i ^ star alpha`, which differ from
   integrals over the dual cells by `O(h^2)` (D.1).
2. The reconstruct-and-integrate star is high order, sparse and gives
   **true cell integrals on both grids**. It is PAM's stencils in the
   uniform interior. It is not symmetric at walls or on curvilinear grids,
   and no sparse or dense star that is symmetric in the cell-by-cell
   pairing can be: the cap is second order there (D.2).
3. So of the three properties (sparse, exactly symmetric, cell integrals on
   both grids) a star has two. The third combination, exactly symmetric
   with cell integrals on both grids, is the cross-paired star: a solve in
   each direction, and its symmetry is in the pairing built from the two
   bases, not the cell-by-cell one (D.3).
4. All three variants are high order **up to the walls** on every layout
   and on mapped grids. Whatever uses the dual basis at walls (a
   dual-sourced mass matrix, the cross-paired star) needs natural boundary
   data for that; the reconstruct-and-integrate star does not (E.4). The
   wall rows of the cross-paired star itself reach about 3 at order 4
   while Poisson stays at 4.

## D. The three variants

Chris decided on 2026-12-08: the mass matrix is the default Galerkin star,
and reconstruct-and-integrate and the cross-paired star are selectable
variants.

### D.1 Mass matrix (default)

`star = D M`: `(star a)_i = s_i (W_i, w Pi a)` with `W` the MGD basis of
the source complex (`sparse_from`) and `Pi a` the reconstruction. Sparse,
`M` symmetric positive definite on every geometry and at every wall; the
other direction is `M^{-1} D`.

- **What the range side holds.** The entry for the cell paired with `i` is
  `int W_i ^ star alpha`: the starred field integrated against basis
  function `i`, which is spread over `2p` cells. An integral over the dual
  cell itself is a different weighted integral of the same field. In 1D on
  a uniform grid, 0-forms: the mass matrix row gives `h u(x_i)` to order
  `p + 1`, the dual-cell integral is `h u(x_i) + h^3 u''/24`. Whitney has
  the same `O(h^2)` gap, hidden by its own second-order error.
- **Where that matters.** Only where a range-side value is read as a cell
  integral: data set directly on that side with `de_rham`, the interior
  product, Lie derivative and `ProxyReconstruction` of a range-side form,
  natural boundary data, plots. Those are second order on that side, as
  they are with Whitney. Inside the codifferential and the Hodge Laplacian
  the star and its inverse cancel, and the method is the finite element
  method of the MGD complex: full order.
- **Data on the range side:** to put a field `beta` there, take the de
  Rham map of `star^{-1} beta` (the same field as a form of the source
  side) and apply the star. Order `p + 1` in the study. No separate map
  to basis-weighted integrals is planned.
- **Guidance** (documented): keep advected and plotted quantities on the
  source side of their pair, choosing `sparse_from` per pair accordingly,
  or use one of the other two variants.

### D.2 Reconstruct and integrate (variant)

`star_{ij} = s_i int_{target cell i} star_w W_j`: reconstruct the source
cochain with the MGD basis of the source complex, apply the continuum
star, and take the de Rham map on the other complex. Sparse; the other
direction is its inverse, a solve. `sparse_from` picks the source complex.

- **Both sides hold cell integrals**, to order `p + 1` (order `p` in some
  wall rows at order 4, table in C). Every operator that reads cochains as
  integrals works on both sides at the order of the star.
- **Rectilinear grids:** a tensor product of 1D factors, point evaluation
  of the histopolant along the axes of the source cell and integration of
  the interpolant along the axes of the target cell. In the uniform
  interior the first factor is PAM's deconvolution stencil, so this is
  `HodgeScheme::HighOrder` of the `Full` kind with different convolution
  weights and with one-sided rows at walls in place of symmetric
  truncation.
- **Not symmetric** at walls and on curvilinear grids, so
  `<a, star a>` is not a symmetric form there: the Hodge Laplacian built
  from it is not a symmetric matrix and discrete energies are conserved to
  truncation error, not to round-off. Symmetric and positive definite on
  uniform periodic grids. `star star = +-1` holds by construction. In 1D
  the symmetric part stays positive definite at walls; in 2D and 3D and on
  maps that is to be measured, with a `TypeError` or documented limit if
  it fails.
- **No high-order symmetric fix exists** (C, obstruction): the cell
  pairing itself is asymmetric at `O(h^2)` at walls and on smooth maps, so
  any star that is exactly symmetric in the cell-by-cell pairing is second
  order there as a map between cell integrals. In the pairing built from
  the two bases (`int Pi a ^ Pi~ b`) the variant is symmetric to order
  `p + 1` on smooth fields, not exactly (about 1% as a matrix). Exact
  symmetry in that pairing is the cross-paired star (D.3).
- **At order 2** it is `[1, 6, 1]/8` across the source cells, not the
  Whitney mass matrix.

### D.3 Cross-paired (variant)

The dual grid is a tensor-product, topologically structured grid like the
primal one, so it gets its own MGD basis `W~`: nodes at the dual vertices
(reference cell centres) plus, along bounded axes, the wall vertices as the
nodes of the extended boundary cells (natural data, E.4). Dual cochains
stay integrals over dual cells, `W~` reconstructs them, and
`d~ Pi~ = Pi~ d~`.

- **Cross pairing** (metric free): for primal `k`-cells `i, j`,
  `(P_k)_{ij} = int W~_i ^ W_j`, the dual `(n-k)`-basis function of the
  dual cell crossing `i` wedged with the primal `k`-basis function of
  `j`, with the orientation signs of the pairing. It is the discrete
  `int alpha ^ beta~` of the reconstructions. In reference coordinates it
  is a tensor product of 1D cross matrices (`int e~ phi` and `int phi~ e`
  per axis), the same on every map, sparse, with condition number about 2.
- **Star, primal metric** (`sparse_from Primal`): `star a = b` with
  `P_k^T b = D M_k a`, that is `star = P^{-T} D M`: the reconstruction of
  `b` tested against every primal basis function equals
  `(W_j, w star Pi a)`. Other direction: `M^{-1} D P^T`.
- **Star, dual metric** (`sparse_from Dual`): `star = D M~^{-1} P`, the
  `L^2` projection of `star Pi a` onto the dual space, with `M~` the dual
  mass matrix. Other direction: `P^{-1} M~ D`. So `sparse_from` here picks
  the complex whose mass matrix carries the metric and the material; the
  other complex enters only through `P`.
- **Both sides hold cell integrals**, to order `p + 1` and better away
  from walls (table in C); data for dual-hosted forms are ordinary de Rham
  maps, and every operator that reads cochains as integrals works on both
  sides.
- **Symmetry.** `P^T star = D M` is symmetric positive definite up to the
  signs, on every grid and at every wall: the star is self-adjoint and
  positive in the cross pairing `<a, b~>_P = a^T P^T b~`, and
  `<a, a>_star = a^T D M a` is the finite element energy, conserved to
  round-off. In the cell-by-cell pairing it is symmetric on uniform
  periodic grids and at `p = 1`, not next to walls or on maps at
  `p >= 3` (the obstruction of D.2 applies to it too).
- **Identities.** `star star = +-1` by construction.
  `P_k^T d~ = +- d^T P_{k+1}^T` exactly (both bases commute with `d`), so
  `star^{-1} d~ star = +- M^{-1} d^T M`: the codifferential is exactly the
  finite element adjoint of `d`, and primal-hosted problems have the same
  solutions as with the mass matrix.
- **No sparse direction.** Each direction is one solve, with `P` one way
  and with `M` the other. `assemble()` throws in both directions; block
  and mixed formulations get the sparse pieces `HodgeStar::mass()` and
  `HodgeStar::cross_pairing()` instead.
- **At order 2** it is `P^{-T} D M` with the Whitney bases, not the
  Whitney mass matrix; more accurate as a map to dual-cell integrals
  (order 4 against 2 for 0-forms on periodic grids).

### D.4 Side by side

| | Mass matrix | Reconstruct and integrate | Cross-paired |
|---|---|---|---|
| Sparse direction | `D M` | `R~ star Pi` | none |
| Solves | CG with `M`, one direction | GMRES, one direction | `P` one way, CG with `M` the other |
| Symmetric positive definite | always, cell-by-cell pairing | uniform periodic grids only | always, in the cross pairing |
| Range side holds | basis-weighted integrals | cell integrals | cell integrals |
| Order at walls, every layout | `p + 1` | `p + 1` (`p` in some rows at order 4) | `p + 1` for Poisson (about `p` in the star's wall rows at order 4) |
| Reads natural data at walls | dual-sourced only | no | yes, both directions |
| Mapped geometries | yes | yes | yes |
| Order 2 | the Whitney star | `[1, 6, 1]/8` | `P^{-T} D M` of the Whitney bases |
| Codifferential | exact adjoint of `d`, symmetric Laplacian | exact adjoint in a non-symmetric form | exact finite element adjoint of `d` |
| Energy conservation | round-off | truncation error at walls and on maps | round-off, with `a^T D M a` |

## E. The star

### E.1 Options and API

Suggested (J.2): the MGD stars are `HodgeScheme::Galerkin` with an order
and a variant.

```cpp
enum class GalerkinVariant { Mass, Reconstruct, CrossPaired };
struct HodgeOptions {
    HodgeScheme scheme = HodgeScheme::Diagonal;
    int order = 0;  // 0: the scheme's default (HighOrder 4, Galerkin 2)
    GalerkinVariant galerkin_variant = GalerkinVariant::Mass;
    ...
    static HodgeOptions galerkin(int quadrature_points = 0, int order = 2,
                                 GalerkinVariant variant = GalerkinVariant::Mass);
    static HodgeOptions mgd(int order = 4, GalerkinVariant variant = GalerkinVariant::Mass);
};
```

- `order` 2, 4, 6 for `Galerkin` (`p = 1, 3, 5`); other values throw
  `TypeError` (J.6 on order 8). The default of `order` becomes 0, meaning
  "the scheme's default", so `HodgeOptions(HodgeScheme::Galerkin)` keeps
  building the Whitney star and `HighOrder` keeps order 4.
- `sparse_from`: unchanged, the source complex of the sparse direction,
  `Primal` for every pair by default (J.7). For `CrossPaired` it picks the
  complex whose mass matrix carries the metric (D.3).
- `HodgeStar::mass()` (the operator `D M` of the metric side) for `Mass`
  and `CrossPaired`, and `HodgeStar::cross_pairing()` (`P`) for
  `CrossPaired`: sparse, assemblable `LinearOperator`s for block systems
  and for energies.
- `LinearOperator::is_symmetric()` (the query the curvilinear plan
  deferred) is added, meaning symmetric in the cell-by-cell pairing: true
  for `Mass`, false for `Reconstruct` and `CrossPaired` unless every axis
  is periodic and the geometry rectilinear. Solvers and
  `SkewLieDerivative`-style checks can then refuse or warn.
- Python mirrors: `GalerkinVariant`, `HodgeOptions.galerkin(...)`,
  `HodgeOptions.mgd(...)`.

### E.2 Directions and solves

| Variant | Sparse direction (source = `sparse_from`) | Other direction |
|---|---|---|
| `Mass` | `D M` | `M^{-1} D` of the reciprocal material, CG with Jacobi (as now) |
| `Reconstruct` | `R~ star_w Pi` | its inverse, GMRES preconditioned by the diagonal or lumped star (as `HighOrder`) |
| `CrossPaired` | none: `P^{-T} D M`, a solve with `P` | `M^{-1} D P^T` of the reciprocal material, CG with Jacobi |

The study's condition numbers of `M` do not grow with `N` (2.5 to 16 in
1D, the product of the per-axis numbers in `n` dimensions), so iteration
counts stay bounded. For `Reconstruct` the inverse of the reciprocal
material is not the inverse of the star (no symmetry argument), so the
other direction is the true inverse and `star_w^{-1} = star_{1/w}` holds
only to the order of the scheme. Solves with `P` (condition number about
2, no metric, no material) are exact tensor-product banded solves on the
reference grid where each axis is on one rank, and a few Krylov iterations
otherwise (F.4).

### E.3 Degrees, layouts, minimum sizes

- Every degree `k = 0..n`, in 1 to 3 dimensions, both grid mappings, both
  orientations, bundle-valued forms (componentwise), the 2D
  1-form/`(n-1)`-form readings (`FieldKind`) as for Whitney.
- Rectilinear grids: the nodes are the actual vertex positions of the
  axis, so every `AxisLayout` works (Lagrange interpolation on the
  non-uniform nodes next to walls; the study measured full order on
  `UniformDual`). Periodic axes are uniform.
- An axis needs at least `p + 1` cells, so the stencils have distinct
  nodes. Fewer throws `TypeError` when the star is built.
- At `k = n` the MGD mass matrix is not diagonal for `p >= 3`
  (`e (x) e (x) e`, half-bandwidth `p - 1` per axis), unlike Whitney.

### E.4 Walls

- **Primal-sourced, both variants:** the wall vertices are dofs (essential
  conditions as constrained dofs, unchanged), stencils shift inward, and
  for `Reconstruct` the target dual cells cut by the wall are integrated
  over their part inside. No extended cells are involved. Full order in
  the study.
- **Dual-sourced `Reconstruct`:** inward-shifted stencils over the dofs
  only (the values of the extended boundary cells are never read). Linear,
  full order in the study, except the rows of the wall vertices fed by dual
  `n`-forms: order 1, 3 and 6 at orders 2, 4 and 6.
- **Dual basis in `Mass` (dual-sourced) and `CrossPaired` (always):** the
  dual node set along a bounded axis is the wall vertex, the reference
  centres and the other wall vertex, and the functions of the extended
  boundary cells (on the walls) are not dofs. Two rules (J.3):
  - **Read natural data** (suggested): keep them as columns that read the
    values of the extended boundary cells, like `d` does. The star is
    affine, its matrix holds the linear part and `boundary_lift` gives the
    rest; full order (study: 2, 4, 6, and a smaller error at `p = 1`). The
    inverse of a direction that reads them needs the natural data of its
    result: an overload takes them (`apply(x, y, result_boundary)`), and
    without them they are zero (study, `CrossPaired` dual-hosted Poisson:
    order 2 without, 4 and 6 with). Problems with inhomogeneous wall data
    on that side pass them, or are posed in weak form (the sparse star or
    `mass()` applied to the right-hand side). One rule for all orders
    changes the existing
    order-2 star next to walls (the `TODO.md` item on first-order max-norm
    accuracy at cut cells names this option).
  - **Merge** (what the Whitney star does now): fold them into the inner
    functions by extrapolation. Linear, but second order at every `p`
    (study: 2, 2, 2 for every extrapolation degree tried).

### E.5 Mapped geometries

- The basis lives on the reference grid, as Whitney does, so every mapped
  geometry works, orthogonal or not. `Mass` integrates over the source
  n-cells; `Reconstruct` integrates `star W_j` over the target
  `(n-k)`-cells: in reference coordinates the entry is
  `int_{target cell i} c_j C_k(g^{-1})_{A_j A_i} sqrt(g) dxi^{A_i^c}`, the
  same compound inverse metric and material proxies as the mass matrix,
  on a lower-dimensional quadrature (pieces split at the source planes).
- The cross pairing `P` is the same as on the reference grid (the wedge
  pulls back without the metric); only the mass matrices see the map.
- Accuracy is capped by the geometry: CG coordinates of degree `r`
  represent the domain to `O(h^{r+1})`, so order 6 needs an analytic map
  and degree 3 coordinates give at most order 4. Suggested (J.8): allow
  every order on every map and document the cap with measured rates.
- Barycentric dual vertices: a dual-sourced direction reconstructs on the
  images of the reference dual boxes, and a primal-sourced `Reconstruct`
  integrates over dual cells, which are barycentric patches. The second is
  consistent if the target integration uses the barycentric patches of the
  geometry (planned); the first is an `O(h^2)` mismatch, and so is the
  dual basis of `CrossPaired`. Suggested (J.9): `TypeError` at order 4 or
  6 with `DualPlacement::Barycentric` for a dual-sourced direction and for
  `CrossPaired`.

### E.6 Materials and quadrature

- Scalar, diagonal and full tensor materials inside the integrals of both
  variants, exactly as for Whitney; piecewise-constant materials per
  primal n-cell keep their pieces. Smooth materials keep the order. A
  material discontinuous across cell faces limits the order, as for any
  Galerkin or reconstruction method.
- Default Gauss points per axis per piece: `p + 1` on rectilinear
  geometries (exact without a material), `p + 1 + r` for CG coordinates of
  degree `r`, `p + 4` for an analytic map. At `p = 1` these are the current
  defaults (2, `r + 2`, 5). `P` is integrated exactly with `p + 1` points
  on the common refinement of the two grids, and never sees the material.

## F. Implementation

### F.1 Per-axis basis tables

A new internal header `src/stag/mgd_basis.hpp`: for one axis, a source
complex (primal or dual), the axis grid (or the reference grid of a mapped
geometry) and `p`, an `AxisBasis` that returns, for a source cell and a
point in it, the global node indices and values of the nonzero `phi`
(`p + 1` of them) and `e` (`p` of them), with periodic wrapping, inward
stencils at walls and, for the dual complex, the extended boundary nodes
flagged or excluded (E.4). Plain data, copyable to the device. At `p = 1`
it returns exactly the Whitney coefficients of `galerkin.cpp`. It also
gives the 1D factors of `Reconstruct` on rectilinear grids (`e_j` at the
target vertices and `int phi_j` over the target intervals) and the 1D
cross matrices of `CrossPaired` (`int e~_i phi_j`, `int phi~_i e_j` on the
common refinement of the two node sets).

### F.2 Mass matrix: generalizing `galerkin_star`

The loop structure stays (source cells, pieces, Gauss points, Jacobians,
materials, `minor_det` / tensor proxies, owned-row filter, row signs).
What changes:

- The list of local faces (`2^{n-k}` per stratum) becomes the list of
  active basis functions of the cell: for each stratum `A`, the tensor
  product over axes of `AxisBasis` entries (`e` along `A`, `phi` across).
  Up to `(p+1)^n` functions for `k = 0` (64 at order 4, 216 at order 6 in
  3D).
- Columns are written with **global** indices computed from the DMStag
  ownership ranges, so the star needs no wider topology stencil than the
  Whitney star (width 1), although its rows reach `p` cells away (J.10).
- The dual wall rule: a second COO matrix for the boundary columns that
  `apply` adds from the ghost values (natural data), or the existing clamp
  generalized to extrapolation weights (merge).

### F.3 Reconstruct and integrate

- **Rectilinear, no material or a material constant along the stencil:**
  the 1D factors of F.1 go into the fused wide-row stencil kernel of
  `HodgeScheme::HighOrder` (`src/stag/hodge_high_order`), which already
  takes per-axis tables by global index and has a matrix-free apply. New:
  non-symmetric wall rows, so a transposed kernel (scatter with atomics),
  which also removes the `TODO.md` item on the assembled transpose of the
  high-order star.
- **Mapped geometries and general materials:** a host COO assembly like
  F.2, looping over target cells and their pieces, with the lower-
  dimensional quadrature of E.5, into `MATAIJKOKKOS`.
- **Inverse:** matrix-free GMRES on the sparse direction with the
  diagonal-star Jacobi preconditioner of the high-order stars
  (`LinearSolverOptions::pc_type`); on non-orthogonal maps, where the
  diagonal star does not exist, the lumped mass matrix.

### F.4 Cross-paired star

- **Mass matrices:** F.2, for the primal basis or the dual basis
  (`sparse_from`), with the natural-data columns of the dual basis.
- **`P`:** applied matrix free as a tensor product of the 1D cross
  matrices (one banded matrix-vector product per axis along pencils, a
  Kokkos kernel with its transpose), and assembled by COO for
  `cross_pairing()->assemble()`. Its boundary columns (extended boundary
  cells) are a second small operator, as in F.2.
- **Solves with `P`:** per-axis banded LU of the 1D cross matrices
  (non-symmetric, half-bandwidth `p`), applied along pencils, exact. This
  needs each bounded or periodic axis on one rank along the pencil;
  otherwise GMRES on the matrix-free `P` with no preconditioner (condition
  number about 2 per axis). A distributed banded solve is in F.6.
- **Star:** a composition of the two (`apply`, `apply_transpose` matrix
  free); `assemble()` throws `TypeError` in both directions.

### F.5 Cost

Nonzeros per row, 3D, rectilinear (components decoupled):

| Degree | order 2 | order 4 | order 6 |
|---|---|---|---|
| `Mass`, `k = 0` | 27 | 343 | 1331 |
| `Mass`, `k = 1` (per component) | 9 | 245 | 1089 |
| `Mass`, `k = 2` (per component) | 3 | 175 | 891 |
| `Mass`, `k = 3` | 1 | 125 | 729 |
| `Reconstruct`, `k = 0` | 27 | 125 | 343 |
| `Reconstruct`, `k = 1` (per component) | 9 | 75 | 245 |
| `Reconstruct`, `k = 2` (per component) | 3 | 45 | 175 |
| `Reconstruct`, `k = 3` | 1 | 27 | 125 |

On mapped grids the components of 1- and 2-forms couple (about 3x more).
The naive cell loop for `M` costs `O((p+1)^{3n})` per cell. That is fine at
order 4, but at order 6 in 3D it is minutes on the host for `32^3` cells,
and the matrix is several hundred MB. `Reconstruct` is 3 to 6 times
smaller. `CrossPaired` stores one mass matrix and only 1D cross matrices.

### F.6 Fast paths (later step)

- **`Mass`, rectilinear without a material** (or with a material constant
  per axis): `M` is the Kronecker product of 1D mass matrices, assembled
  directly, and its inverse is a tensor-product banded solve (exact, no
  Krylov) where each axis is on one rank. The same 1D factors precondition
  the CG solve on mapped grids.
- **Distributed tensor-product solves** for `P` (and for `M` on
  rectilinear grids): a gather per pencil or parallel cyclic reduction, in
  place of the Krylov fallback.
- **Sum factorization** of the cell integrals (per-axis contractions,
  `O((p+1)^{n+1})` per cell), as a Kokkos kernel.
- **Matrix-free application** of `M` by the same kernel, with its
  transpose (symmetric up to signs, so the forward kernel with the signs
  moved), as `AGENTS.md` asks for operators whose action is matrix free.
  Needs ghost width `p`, so it is chosen only when the topology's stencil
  width allows it, and assembly stays available.

## G. Everything else

1. **Boundary star:** the curvilinear plan's Galerkin `BoundaryHodgeStar`
   (Whitney forms on boundary faces) gets the three variants on the
   boundary grid with the same `AxisBasis` tables, so natural data can be
   converted at high order.
2. **Proxy reconstruction:** optional `ProxyReconstruction` with the MGD
   basis (`ProxyOptions::basis`), giving point values of cochains that are
   cell integrals to order `p + 1` for output and `declib.post`. Suggested
   in J.11.
3. **Solvers:** nothing new for `Mass`: the weak/mixed route of the
   curvilinear plan keeps every block sparse. With `Reconstruct` the
   Laplacian is not symmetric on bounded or curvilinear grids, so CG-based
   defaults check `is_symmetric()` and fall back to GMRES. With
   `CrossPaired`, `codifferential` and `hodge_laplacian` nest two solves,
   so the documented route is the block form with `mass()` and
   `cross_pairing()`, where every block is sparse and the system is
   symmetric after multiplying by `P^T`.
4. **Interior product, Lie derivative:** unchanged; high order on both
   sides with `Reconstruct` and `CrossPaired`, on the source side with
   `Mass` (D.1).
   `SkewLieDerivative` keeps requiring a diagonal star.
5. **Pairings and inner products:** `InnerProduct` built from a
   `CrossPaired` star uses `mass()` (`a^T D M a`), so it is symmetric
   positive definite; the cell-by-cell `TopologicalPairing` is unchanged,
   and a `CrossPairing` operator (`a^T P^T b~`, the pairing of the
   reconstructions) is added next to it (J.4).
6. **Checkpointing:** nothing to store (options are not saved). Forms keep
   their values.
7. **`HighOrder` next to the MGD stars:** all stay. A table in the docs
   compares them:

   | | `HighOrder` | MGD `Mass` | MGD `Reconstruct` | MGD `CrossPaired` |
   |---|---|---|---|---|
   | Geometries | rectilinear | all | all | all |
   | Symmetric | yes | yes | uniform periodic only | in the cross pairing |
   | Order at walls | 1, or 2 on shifted layouts | full | full | full |
   | Range side | point values (`Pam`) or cell integrals (`Full`) | basis-weighted integrals | cell integrals | cell integrals |
   | Materials | no | yes | yes | yes |
   | Sparse direction | yes | yes | yes | no |
   | Row width per axis (order 4) | 3 | 5 to 7 | 3 to 5 | 5 to 7 (`M`), 7 (`P`) |

8. **DMPlex:** out of scope (tensor-product construction). Recorded in
   `TODO.md`.

## H. Tests

Same rules as always: dimensions 1 to 3, both grid mappings, both
orientations, periodic and bounded axes, at least 4 cells per axis (and
`p + 1`), 1, 2 and 4 ranks.

1. **Basis tables** (`AxisBasis`): histopolation, interpolation, partition
   of unity, polynomial reproduction to degree `p` / `p - 1`, `d` of the
   reconstruction equals the reconstruction of `d`, on every layout and
   both complexes; `p = 1` equals the Whitney coefficients.
2. **Order 2 regression:** the order-2 `Mass` matrices equal the current
   Galerkin star to round-off on every geometry kind (except next to walls
   if J.3 switches the rule, where the new expected values are checked
   instead).
3. **Identities, `Mass`**, orders 4 and 6, both `sparse_from` choices:
   `D M` symmetric up to row signs, positive definite, `star star = +-1`,
   codifferential adjointness, apply / assemble / transpose agreement,
   capability contract (`tests/test_contract.cpp`).
4. **Identities, `Reconstruct`:** `star star = +-1`, apply / assemble /
   transpose agreement (matrix-free transpose kernel against the assembled
   matrix), contract; symmetric and positive definite on uniform periodic
   grids; the interior rows equal the `HighOrder` deconvolution stencils;
   exact on the polynomial fields the basis reproduces (both sides are
   cell integrals, so this is an exact patch test on rectilinear grids);
   `is_symmetric()` values.
5. **Identities, `CrossPaired`:** `P^T star = D M` (symmetric positive
   definite up to signs), the commuting identity
   `P_k^T d~ = +- d^T P_{k+1}^T`, `star star = +-1`, codifferential equal
   to the finite element adjoint, energy `a^T D M a` positive, `P` and its
   exact tensor-product solve against the assembled `cross_pairing()` and
   the Krylov path, `mass()` against the `Mass` star, apply / transpose
   agreement, `assemble()` throws, contract.
6. **Convergence:** `Mass`: star of the de Rham map against the
   basis-weighted integrals (quadrature in the test); `Reconstruct` and
   `CrossPaired`: star of the de Rham map against the de Rham map of the
   continuum star on the other complex, in both directions. Hodge Laplacian and Poisson, primal- and dual-hosted,
   essential and natural conditions (with the result's wall data for
   `CrossPaired`, E.4), periodic and bounded grids (all four layouts), the curvilinear maps of `tests/mapped_common.hpp` (analytic
   for order 6, CG 3 for order 4). Interior product of a range-side form
   with `Reconstruct` and `CrossPaired` at the order of the
   reconstruction. Rates recorded in the docs.
7. **Materials:** a constant tensor reproduces a linear change of
   variables; a smooth material keeps the order.
8. **Python:** mirrors, the three variants, one convergence check each.
9. **Runtime:** the C++ suite already takes about 18 minutes, and
   order-6 matrices in 3D are large, so the identity tests run on small
   grids and the 3D convergence tables move to a convergence executable
   (like `declib_interior_convergence`), with 1D and 2D rates in CTest
   (J.12).

## I. Documentation and order of work

Documentation as `AGENTS.md` asks, in each step's pull request:
`linear-operators.rst` (the Galerkin section becomes "Galerkin Hodge
stars: Whitney and MGD bases": the bases, the three variants and what
each side holds, the cross pairing, the symmetry obstruction, walls,
orders, measured rates, the comparison table of G.7), a figure of the 1D
`phi` and `e` functions for
`p = 1, 3, 5` on the primal and dual grids and of the two kinds of
range-side integral in `make_figures.py`, `pairings.rst` (the inner
product from each variant, the cross pairing), `boundary-conditions.rst`
(the dual basis at walls, natural data of results), `solvers.rst`
(non-symmetric Laplacians with `Reconstruct`, block forms with
`CrossPaired`), README status list,
`testing.rst`, `architecture.rst`.

Each step is its own pull request on a new branch, started on Chris's go:

1. **Basis and mass matrix.** `AxisBasis` (F.1), `HodgeOptions` order and
   variant plumbing (E.1), generalized `galerkin_star` with global column
   indices (F.2), both directions, every geometry and material, dual walls
   by the J.3 rule, `mass()`; H.1 to H.3, H.6 and H.7 for `Mass`, Python,
   docs.
2. **Reconstruct and integrate.** Rectilinear stencil path with the
   transposed kernel, mapped COO path, GMRES inverse, `is_symmetric()`
   (F.3); H.4, H.6 to H.8 for `Reconstruct`; positive definiteness
   measured in 2D and 3D; docs with the obstruction argument.
3. **Cross-paired star.** 1D cross matrices, matrix-free `P` with exact
   tensor-product solves and the Krylov fallback, both directions,
   results' natural data, `cross_pairing()`, `CrossPairing`, inner product
   through `mass()` (F.4, G.5); H.5 to H.8 for `CrossPaired`; a closer look
   at the order-4 wall rows of the star (C, finding 4); block-form example.
4. **Performance.** Kronecker fast path and tensor-product inverse /
   preconditioner on rectilinear grids, distributed tensor-product solves,
   sum-factorized Kokkos kernel, matrix-free application where the stencil
   width allows (F.6); a benchmark entry in
   `performance-portability.rst`.
5. **Boundary star and reconstruction.** MGD `BoundaryHodgeStar` (G.1) and,
   if wanted, MGD `ProxyReconstruction` (G.2). Delete this file and update
   `TODO.md`.

Steps 2 and 3 are independent once step 1 is in.

## J. Decisions and open questions

Decided by Chris:

- **2026-12-07:** the work starts after the curvilinear plan has landed.
- **2026-12-08:** the mass matrix is the default Galerkin star, with
  reconstruct-and-integrate as a selectable variant (D).
- **2026-12-08:** the cross-paired star (a solve in each direction,
  exactly symmetric in the cross pairing, cell integrals on both grids) is
  a selectable variant too (D.3).

Open, each with a suggested default:

1. **The basis.** Is the MGD basis the one in B (Galerkin difference nodal
   functions of odd degree, edge functions `e_j = -sum_{l<=j} phi_l'`,
   inward-shifted stencils at walls)? Which paper should the docs cite
   for MGD? *Default: B as written, citing Banks and Hagstrom (2016) for
   Galerkin differences and Gerritsma for edge functions, plus the MGD
   reference you give.*
2. **API.** `order` and `GalerkinVariant { Mass, Reconstruct, CrossPaired }` on
   `HodgeScheme::Galerkin` (with the `order` default changed to 0 = scheme
   default, and `HodgeOptions::mgd()`), or separate schemes? Are the
   variant names right? *Default: as in E.1.*
3. **The dual basis at walls** (dual-sourced mass matrix, cross-paired
   star). Read natural boundary data (affine star, full order, the
   inverse takes the result's natural data or assumes zero) or merge
   (linear, order 2 at walls)? Should the order-2 (Whitney) star switch to
   the same rule? *Default: read natural data at every order, including
   2, so there is one rule.*
4. **Pairing and inner product with the cross-paired star.** Its inner
   product through `mass()` (`a^T D M a`), and a new `CrossPairing`
   operator next to the cell-by-cell `TopologicalPairing`, which stays the
   default pairing everywhere else? *Default: yes to both.*
5. **`Reconstruct` where its symmetric part is not positive definite** (if
   that happens in 2D/3D or on strongly distorted maps): `TypeError`, or
   allow and document? *Default: measure in step 2, then allow and
   document.*
6. **Orders.** 2, 4, 6 only, or also 8 (`p = 7`, 3375 nonzeros per 0-form
   row of the mass matrix in 3D)? *Default: 2, 4, 6; 8 in `TODO.md`.*
7. **Default `sparse_from`.** Keep `Primal` for every pair for both
   variants? *Default: keep `Primal`.*
8. **Orders above the geometry's accuracy** (order 6 on CG coordinates of
   degree 3 or less): allow and document, or `TypeError`? *Default: allow
   and document.*
9. **Barycentric dual vertices** with a dual-sourced direction at order 4
   or 6: `TypeError`, or allow with a documented `O(h^2)` cap? *Default:
   `TypeError`.*
10. **Assembly indices.** Global COO indices (works with stencil width 1),
    or require a topology stencil width of at least `p`, as `HighOrder`
    requires `order / 2 - 1`? *Default: global indices for assembled
    matrices; the matrix-free kernels need the width they reach.*
11. **MGD `ProxyReconstruction`** (G.2): include in step 4? *Default: yes.*
12. **Test budget.** Identities in CTest everywhere on small grids, 1D/2D
    rates in CTest, 3D rate tables in a separate convergence executable?
    *Default: yes.*
13. **Order of steps 2 and 3.** Reconstruct-and-integrate first, then the
    cross-paired star, or the other way round? *Default: as numbered.*
