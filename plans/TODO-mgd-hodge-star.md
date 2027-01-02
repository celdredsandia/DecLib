# Plan: high-order Galerkin Hodge stars from the mimetic Galerkin difference basis

This file is a plan, not documentation. It describes what to change, how
the changes build on the code that will exist when the work starts, how
they are tested and documented, and the decisions Chris made (section J,
his review of 2026-12-08).

**Status: complete.** All five steps are in (the last is "As built, step
5" at the end of section I). Chris asked (2026-12-11) to keep finished
plans in the `plans/` folder rather than delete them; open items are in
`TODO.md`.

Scope, as requested: a Galerkin Hodge star that uses the **mimetic
Galerkin difference (MGD) basis** in place of the lowest-order Whitney
basis. At the lowest order the two bases are the same, so the Whitney
basis of the existing `HodgeScheme::Galerkin` star is the order-2 member of
the family; orders 4 and 6 are new. The star keeps everything the Galerkin
star has now: both directions of each primal-dual pair with the user
choosing the sparse side (`HodgeOptions::sparse_from`), the Krylov
inverse, rectilinear and mapped geometries, scalar and tensor materials.

Two variants, as Chris decided on 2026-12-08 (section D): the **mass
matrix** of the MGD basis is the default (sparse, symmetric everywhere,
the Whitney star at order 2), and the **cross-paired** star (one MGD basis
per complex, joined by a metric-free cross pairing) keeps cell integrals
on both grids and exact symmetry in that pairing, with a solve in each
direction. A third candidate, reconstruct and integrate, was dropped
because it is not symmetric (D.4).

Starting point: the work starts once the curvilinear geometry plan has
fully landed (it has; its decisions are in `TODO.md`), so this plan assumes
its steps are in (the three
low-order stars, curved boundary stars with full tensor materials, the
mixed-form solver route, extrusion on mapped grids). The shifted wall
layouts (`AxisLayout`) and their closures for `HodgeScheme::HighOrder` are
already in. It does not depend on anything else.

Contents

- A. What exists when the work starts
- B. The MGD basis
- C. What a 1D study measured
- D. The two variants
- E. The star
- F. Implementation
- G. Everything else
- H. Tests
- I. Documentation and order of work
- J. Decisions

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

Galerkin difference nodal functions with edge functions derived from them
so that the de Rham complex commutes. Chris confirmed the construction
(J.1). References for the docs: Eldred and Le Roux, "Dispersion analysis
of compatible Galerkin schemes for the 1D shallow water model", J. Comput.
Phys. 2018, doi:10.1016/j.jcp.2018.06.007
(<https://www.sciencedirect.com/science/article/abs/pii/S0021999118303851>),
and Eldred and Le Roux, "Dispersion analysis of compatible Galerkin
schemes on quadrilaterals for shallow water models", J. Comput. Phys. 2019
(<https://www.sciencedirect.com/science/article/abs/pii/S0021999119301202>),
with Banks and Hagstrom (2016) for the Galerkin difference functions.

### B.1 One dimension

Nodes `x_0 < x_1 < ... ` on one axis (the primal vertices for primal
sources, the dual vertices for dual sources), odd degree `p = 2m - 1`.

- **Nodal (0-form) functions** `phi_j`: the Galerkin difference cardinal
  functions of Banks and Hagstrom (JCP 313, 2016,
  doi:10.1016/j.jcp.2016.02.042). On the cell `[x_i, x_{i+1}]` a nodal
  field is the degree-`p` Lagrange interpolant through the `p + 1` nodes
  `i - m + 1, ..., i + m` (shifted next to a wall, B.3). Continuous,
  interpolating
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

### B.3 Basis functions at walls

The dofs of a DEC complex are fixed by the grid, so the basis cannot add
ghost dofs outside the domain (the "ghost basis" closure of Galerkin
difference methods). It uses the other closure of Banks and Hagstrom,
extrapolation, written as shifted stencils:

- **Nodal functions.** In the `m - 1` cells next to a wall the degree-`p`
  interpolant uses the `p + 1` nodes nearest the wall, all inside the
  domain, instead of the centred set. That is the same as filling ghost
  nodes by degree-`p` extrapolation of the interior values. The functions
  stay continuous and interpolating, still sum to one, and reproduce
  polynomials of degree `p` up to the wall. The functions of the nodes
  near the wall are one-sided there (the wall node's function is supported
  on `m` cells).
- **Edge functions** are still `e_j = -sum_{l <= j} phi_l'` of those
  nodal functions, so histopolation, `d Pi = Pi d` and the reproduction of
  degree `p - 1` hold at walls with no separate closure.
- **Primal grid:** the wall vertex is a node and a dof (constrained by
  essential conditions as now). On the dual-uniform and shifted layouts
  the nodes next to the wall are not equally spaced; the Lagrange
  interpolant uses their actual positions.
- **Dual grid:** the nodes along a bounded axis are the wall vertex, the
  cell centres, and the other wall vertex, so the first and last cells are
  half cells and the spacing is non-uniform there. The wall node is not a
  dof: it is the extended boundary cell that holds natural data, and its
  basis function multiplies that data (E.4).
- **What it costs** (study, C): the mass matrices stay symmetric positive
  definite with condition numbers independent of `N`, but larger than on
  periodic grids (0-form mass matrix in 1D: 6.7 against 2.6 at order 4,
  15.6 against 2.5 at order 6), and Poisson keeps the full order `p + 1`
  at walls where the periodic interior superconverges at `2p`.
- An axis needs at least `p + 1` cells so that the shifted stencils of the
  two walls have `p + 1` distinct nodes (E.3).

Chris confirmed the extrapolation closure on 2026-12-08 (J.1). The step
that builds the basis measures it in 2D and 3D before anything is built on
it.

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

**Why a symmetric star between cell integrals needs another pairing**
(`symmetry_obstruction.py`). If an `S` that is symmetric in the
cell-by-cell pairing mapped primal cell integrals to dual cell integrals at order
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
2. No star that is symmetric in the cell-by-cell pairing, sparse or not,
   maps cell integrals to cell integrals above second order at walls or on
   curvilinear grids. Of the three properties (sparse, exactly symmetric,
   cell integrals on both grids) a star has two.
3. The cross-paired star has the last two: cell integrals on both grids
   and exact symmetry, in the pairing built from the two bases instead of
   the cell-by-cell one, with a solve in each direction (D.2).
4. Both variants are high order **up to the walls** on every layout and on
   mapped grids. Whatever uses the dual basis at walls (a dual-sourced
   mass matrix, the cross-paired star) needs natural boundary data for
   that (E.4). The wall rows of the cross-paired star itself reach about 3
   at order 4 while Poisson stays at 4.

## D. The two variants

Chris decided on 2026-12-08: the mass matrix is the default Galerkin star
and the cross-paired star is a selectable variant. Hodge stars have to be
symmetric, which rules out reconstruct and integrate (D.4).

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
  or use the cross-paired variant.

### D.2 Cross-paired (variant)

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
  `p >= 3`: by the obstruction in C, no star between cell integrals can
  be, at this order.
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

### D.3 Side by side

| | Mass matrix | Cross-paired |
|---|---|---|
| Sparse direction | `D M` | none |
| Solves | CG with `M`, one direction | `P` one way, CG with `M` the other |
| Symmetric positive definite | always, cell-by-cell pairing | always, in the cross pairing |
| Range side holds | basis-weighted integrals | cell integrals |
| Order at walls, every layout | `p + 1` | `p + 1` for Poisson (about `p` in the star's wall rows at order 4) |
| Reads natural data at walls | dual-sourced only | yes, both directions |
| Mapped geometries | yes | yes |
| Order 2 | the Whitney star | `P^{-T} D M` of the Whitney bases |
| Codifferential | exact adjoint of `d`, symmetric Laplacian | exact finite element adjoint of `d` |
| Energy conservation | round-off | round-off, with `a^T D M a` |

### D.4 Considered and dropped: reconstruct and integrate

`star_{ij} = s_i int_{target cell i} star_w W_j`: reconstruct with the MGD
basis of the source complex, apply the continuum star, integrate over the
other grid's cells. Sparse, cell integrals on both grids at order `p + 1`
up to the walls, PAM's deconvolution stencils in the uniform interior
(`strong1d.py`, `strong_dual1d.py`). Dropped by Chris on 2026-12-08: it is
not symmetric at walls (26% and 39% matrix asymmetry at orders 4 and 6 in
1D) or on curvilinear grids, and by the obstruction in C that cannot be
repaired at high order.

## E. The star

### E.1 Options and API

Decided (J.2): the MGD stars are `HodgeScheme::Galerkin` with an order
and a variant.

```cpp
enum class GalerkinVariant { Mass, CrossPaired };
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
  `TypeError` (J.5 on order 8). The default of `order` becomes 0, meaning
  "the scheme's default", so `HodgeOptions(HodgeScheme::Galerkin)` keeps
  building the Whitney star and `HighOrder` keeps order 4.
- `sparse_from`: unchanged, the source complex of the sparse direction,
  `Primal` for every pair by default (J.6). For `CrossPaired` it picks the
  complex whose mass matrix carries the metric (D.2).
- `HodgeStar::mass()` (the operator `D M` of the metric side) for `Mass`
  and `CrossPaired`, and `HodgeStar::cross_pairing()` (`P`) for
  `CrossPaired`: sparse, assemblable `LinearOperator`s for block systems
  and for energies.
- Python mirrors: `GalerkinVariant`, `HodgeOptions.galerkin(...)`,
  `HodgeOptions.mgd(...)`.

### E.2 Directions and solves

| Variant | Sparse direction (source = `sparse_from`) | Other direction |
|---|---|---|
| `Mass` | `D M` | `M^{-1} D` of the reciprocal material, CG with Jacobi (as now) |
| `CrossPaired` | none: `P^{-T} D M`, a solve with `P` | `M^{-1} D P^T` of the reciprocal material, CG with Jacobi |

The study's condition numbers of `M` do not grow with `N` (2.5 to 16 in
1D, the product of the per-axis numbers in `n` dimensions), so iteration
counts stay bounded. Solves with `P` (condition number about 2, no
metric, no material) are exact tensor-product banded solves on the
reference grid where each axis is on one rank, and a few Krylov iterations
otherwise (F.3).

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

- **Primal basis:** the wall vertices are dofs (essential conditions as
  constrained dofs, unchanged) and stencils shift inward. No extended
  cells are involved. Full order in the study.
- **Dual basis in `Mass` (dual-sourced) and `CrossPaired` (always):** the
  dual node set along a bounded axis is the wall vertex, the reference
  centres and the other wall vertex, and the functions of the extended
  boundary cells (on the walls) are not dofs. Decided (J.3): they **read
  natural data**, at every order including 2. They are kept as columns
  that read the values of the extended boundary cells, like `d` does. The
  star is affine, its matrix holds the linear part and `boundary_lift`
  gives the rest; full order (study: 2, 4, 6, and a smaller error at
  `p = 1`). The inverse of a direction that reads them needs the natural
  data of its result: an overload takes them
  (`apply(x, y, result_boundary)`), and without them they are zero (study,
  `CrossPaired` dual-hosted Poisson: order 2 without, 4 and 6 with).
  Problems with inhomogeneous wall data on that side pass them, or are
  posed in weak form (the sparse star or `mass()` applied to the
  right-hand side). This changes the existing order-2 star next to walls,
  which merges the wall functions into the inner ones now, and closes the
  `TODO.md` item on its first-order max-norm accuracy at cut cells.
  Merging was the alternative: linear, but second order at every `p`
  (study: 2, 2, 2 for every extrapolation degree tried).

### E.5 Mapped geometries

- The basis lives on the reference grid, as Whitney does, so every mapped
  geometry works, orthogonal or not.
- The cross pairing `P` is the same as on the reference grid (the wedge
  pulls back without the metric); only the mass matrices see the map.
- Accuracy is capped by the geometry: CG coordinates of degree `r`
  represent the domain to `O(h^{r+1})`, so degree 3 coordinates give at
  most order 4. Decided (J.7): `stag::PolynomialGeometry` gains CG
  coordinates of **degree 4 and 5**, so that order 6 has a polynomial
  geometry of matching accuracy (G.9). An order above the geometry's
  accuracy still builds, and the docs give the cap with measured rates.
- Barycentric dual vertices: the dual basis lives on the images of the
  reference dual boxes while the dual cells are barycentric patches, an
  `O(h^2)` mismatch that defeats orders 4 and 6. Decided (J.8):
  `TypeError` at order 4 or 6 with `DualPlacement::Barycentric` for a
  dual-sourced `Mass` direction and for `CrossPaired`.

### E.6 Materials and quadrature

- Scalar, diagonal and full tensor materials inside the mass matrix,
  exactly as for Whitney; piecewise-constant materials per primal n-cell
  keep their pieces. Smooth materials keep the order. A material
  discontinuous across cell faces limits the order, as for any Galerkin
  method.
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
flagged (E.4). Plain data, copyable to the device. At `p = 1` it returns
exactly the Whitney coefficients of `galerkin.cpp`. It also gives the 1D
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
  Whitney star (width 1), although its rows reach `p` cells away (J.9).
- The dual wall rule (E.4): a second COO matrix for the boundary columns,
  which `apply` multiplies by the ghost values (natural data). The clamp
  that merges the wall functions goes away, at order 2 as well.

### F.3 Cross-paired star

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
  number about 2 per axis). A distributed banded solve is in F.5.
- **Star:** a composition of the two (`apply`, `apply_transpose` matrix
  free); `assemble()` throws `TypeError` in both directions.

### F.4 Cost

Nonzeros per row of the mass matrix, 3D, rectilinear (components
decoupled):

| Degree | order 2 | order 4 | order 6 |
|---|---|---|---|
| `k = 0` | 27 | 343 | 1331 |
| `k = 1` (per component) | 9 | 245 | 1089 |
| `k = 2` (per component) | 3 | 175 | 891 |
| `k = 3` | 1 | 125 | 729 |

On mapped grids the components of 1- and 2-forms couple (about 3x more).
The naive cell loop for `M` costs `O((p+1)^{3n})` per cell. That is fine at
order 4, but at order 6 in 3D it is minutes on the host for `32^3` cells,
and the matrix is several hundred MB. `CrossPaired` stores one mass
matrix and only 1D cross matrices.

### F.5 Fast paths (later step)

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
   (Whitney forms on boundary faces) gets both variants on the
   boundary grid with the same `AxisBasis` tables, so natural data can be
   converted at high order.
2. **Proxy reconstruction:** `ProxyReconstruction` with the MGD basis
   (`ProxyOptions::basis`), giving point values of cochains that are cell
   integrals to order `p + 1` for output and `declib.post` (decided,
   J.10).
3. **Solvers:** nothing new for `Mass`: the weak/mixed route of the
   curvilinear plan keeps every block sparse. With
   `CrossPaired`, `codifferential` and `hodge_laplacian` nest two solves,
   so the documented route is the block form with `mass()` and
   `cross_pairing()`, where every block is sparse and the system is
   symmetric after multiplying by `P^T`.
4. **Interior product, Lie derivative:** unchanged; high order on both
   sides with `CrossPaired`, on the source side with `Mass` (D.1).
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

   | | `HighOrder` | MGD `Mass` | MGD `CrossPaired` |
   |---|---|---|---|
   | Geometries | rectilinear | all | all |
   | Symmetric | yes | yes | in the cross pairing |
   | Order at walls | 1, or 2 on shifted layouts | full | full |
   | Range side | point values (`Pam`) or cell integrals (`Full`) | basis-weighted integrals | cell integrals |
   | Materials | no | yes | yes |
   | Sparse direction | yes | yes | no |
   | Row width per axis (order 4) | 3 | 5 to 7 | 5 to 7 (`M`), 7 (`P`) |

8. **DMPlex:** out of scope (tensor-product construction). Recorded in
   `TODO.md`.
9. **CG coordinates of degree 4 and 5** in `stag::PolynomialGeometry`
   (degrees 1 to 3 now): Gauss–Lobatto nodes as for degree 3, the node
   layout and shift-periodic seams of the existing degrees, default
   quadrature `p + 1 + r`, checkpoint `degree` 4 and 5 (same format),
   `declib.post` curved cells with the higher-degree basis, Python. An
   analytic map still checkpoints as its degree-2 interpolant unless asked
   for a higher degree (suggested: a `checkpoint_degree` option on
   `AnalyticGeometry`), so that a reloaded mesh can keep order 6.

## H. Tests

Same rules as always: dimensions 1 to 3, both grid mappings, both
orientations, periodic and bounded axes, at least 4 cells per axis (and
`p + 1`), 1, 2 and 4 ranks.

1. **Basis tables** (`AxisBasis`): histopolation, interpolation, partition
   of unity, polynomial reproduction to degree `p` / `p - 1`, `d` of the
   reconstruction equals the reconstruction of `d`, on every layout and
   both complexes; `p = 1` equals the Whitney coefficients.
2. **Order 2 regression:** the order-2 `Mass` matrices equal the current
   Galerkin star to round-off on every geometry kind, except in the rows
   next to walls of a dual-sourced star, where the natural-data rule (J.3)
   replaces the merge and the new values are checked instead.
3. **Identities, `Mass`**, orders 4 and 6, both `sparse_from` choices:
   `D M` symmetric up to row signs, positive definite, `star star = +-1`,
   codifferential adjointness, apply / assemble / transpose agreement,
   capability contract (`tests/test_contract.cpp`).
4. **Identities, `CrossPaired`:** `P^T star = D M` (symmetric positive
   definite up to signs), the commuting identity
   `P_k^T d~ = +- d^T P_{k+1}^T`, `star star = +-1`, codifferential equal
   to the finite element adjoint, energy `a^T D M a` positive, `P` and its
   exact tensor-product solve against the assembled `cross_pairing()` and
   the Krylov path, `mass()` against the `Mass` star, apply / transpose
   agreement, `assemble()` throws, contract.
5. **Convergence:** `Mass`: star of the de Rham map against the
   basis-weighted integrals (quadrature in the test); `CrossPaired`: star
   of the de Rham map against the de Rham map of the continuum star on the
   other complex, in both directions. Hodge Laplacian and Poisson, primal-
   and dual-hosted, essential and natural conditions (with the result's
   wall data for `CrossPaired`, E.4), periodic and bounded grids (all four
   layouts), the curvilinear maps of `tests/mapped_common.hpp` (analytic
   and CG 5 for order 6, CG 3 for order 4; a lower degree shows the
   documented cap). CG degrees 4 and 5 reproduce quartic and quintic maps
   exactly, with the geometry tests of the existing degrees. Interior product of a dual-hosted form
   with `CrossPaired` at the order of the reconstruction. Rates recorded
   in the docs.
6. **Materials:** a constant tensor reproduces a linear change of
   variables; a smooth material keeps the order.
7. **Python:** mirrors, both variants, one convergence check each.
8. **Runtime:** the C++ suite already takes about 18 minutes, and
   order-6 matrices in 3D are large, so the identity tests run on small
   grids and the 3D convergence tables move to a convergence executable
   (like `declib_interior_convergence`), with 1D and 2D rates in CTest
   (decided, J.11).

## I. Documentation and order of work

Documentation as `AGENTS.md` asks, in each step's pull request:
`linear-operators.rst` (the Galerkin section becomes "Galerkin Hodge
stars: Whitney and MGD bases": the bases, the two variants and what each
side holds, the cross pairing, why a star between cell integrals cannot be
symmetric in the cell-by-cell pairing, walls, orders, measured rates, the
comparison table of G.7), a figure of the 1D `phi` and `e` functions for
`p = 1, 3, 5` on the primal and dual grids and of the two kinds of
range-side integral in `make_figures.py`, `pairings.rst` (the inner
product from each variant, the cross pairing), `boundary-conditions.rst`
(the dual basis at walls, natural data of results), `solvers.rst` (block
forms with `CrossPaired`), README status list, `testing.rst`,
`architecture.rst`.

Each step is its own pull request on a new branch, started on Chris's go:

1. **Basis and mass matrix.** `AxisBasis` with the wall treatment of B.3
   (F.1), `HodgeOptions` order and variant plumbing (E.1), generalized
   `galerkin_star` with global column indices and natural-data columns
   (F.2), both directions, every geometry and material, `mass()`; H.1 to
   H.3, H.5 and H.6 for `Mass`, Python, docs.
2. **CG coordinates of degree 4 and 5** (G.9), with the order-6 rates on
   polynomial geometries (H.5).
3. **Cross-paired star.** 1D cross matrices, matrix-free `P` with exact
   tensor-product solves and the Krylov fallback, both directions,
   results' natural data, `cross_pairing()`, `CrossPairing`, inner product
   through `mass()` (F.3, G.5); H.4 to H.7 for `CrossPaired`; a closer look
   at the order-4 wall rows of the star (C, finding 4); block-form example.
4. **Performance.** Kronecker fast path and tensor-product inverse /
   preconditioner on rectilinear grids, distributed tensor-product solves,
   sum-factorized Kokkos kernel, matrix-free application where the stencil
   width allows (F.5); a benchmark entry in
   `performance-portability.rst`.
5. **Boundary star and reconstruction.** MGD `BoundaryHodgeStar` (G.1) and
   MGD `ProxyReconstruction` (G.2). Delete this file and update `TODO.md`
   (including order 8 as a possible later addition).

Steps 2 and 3 are independent of each other once step 1 is in.

**As built, step 1** (branch `claude/mgd-basis-mass-star`):

- `src/stag/mgd_basis.hpp` (`AxisBasis`: nodes, shifted stencils,
  `eval`, storage indices, wall extrapolation weights) and
  `src/stag/global_index.hpp` (`GlobalIndex`: global PETSc index of any
  DMStag point from the ownership ranges; checked against the
  local-to-global mapping). `galerkin_star` takes the degree `p`, builds
  the local functions as tensor products of `AxisBasis` entries, a
  per-point `K[A][B]` metric/material table, global COO indices
  (`assemble_coo_global`) and a `GalerkinBoundary` of natural-data columns
  (held by the rank whose ghost layer has the boundary cell, any row
  owner; applied with `VecSetValues(ADD_VALUES)`). Edge and corner wall
  nodes extrapolate along the face from the first wall axis's boundary
  cells.
- `HodgeOptions::order` default 0 with `effective_order()`,
  `GalerkinVariant` (`CrossPaired` throws "not implemented yet"),
  `galerkin(q, order, variant)`, `mgd(order, variant)`;
  `HodgeStar::mass()` for the three cell-matrix schemes. The inverse
  direction of a dual-sourced pair uses the natural data of the **result
  form** `y` (in place of the `apply(x, y, result_boundary)` overload of
  E.4). `BoundaryHodgeStar` throws for order 4 and 6 until step 5.
- Measured (`tests/test_mgd_star.cpp`): 1D weighted integrals 3.9-4.2 /
  5.9-7.0 for 0-forms on every layout; 1-forms next to walls are order
  `p` at order 6 (4.6-4.9: edge functions reproduce degree `p - 1`).
  Poisson 4.0-5.0 / 6.1-6.9 on every bounded layout (primal Dirichlet,
  dual natural), 3.8-4.0 on maps at order 4 (16-32 cells), 5.5-5.9 at
  order 6 (24-48). Maps are pre-asymptotic on coarser grids (3.2-3.6).
- Not done in this step: the 3D convergence executable (H.8; 3D is
  covered by identities at order 4 on the bounded box), the MGD
  comparison table of G.7 in the docs (with step 3).

**As built, step 2** (branch `claude/mgd-cg-geometry-deg45`):

- `stag::PolynomialGeometry` degrees 4 and 5 with the Gauss-Lobatto nodes
  (`0, 1/2 -+ sqrt(3/7)/2, 1/2, 1` and
  `0, 1/2 -+ sqrt(1/3 +- 2 sqrt(7)/21)/2, 1`), checkpoint `degree` up to
  5, `declib.post.curvilinear.LOCAL_NODES`, Python. The Galerkin default
  quadrature `p + 1 + r` was already in place.
- `AnalyticGeometry::Options::checkpoint_degree` (2 to 5, default 2, G.9):
  above 2 a checkpoint also stores the `degree` attribute and the `nodes`
  dataset of the interpolant of that degree (each rank maps the nodes it
  owns in the node DMDA); `load_manifold` without the map rebuilds that
  polynomial geometry, with the map it keeps the degree;
  `declib.post` reads the nodes when present.
- Measured: the coordinate degree does **not** cap the rate of problems
  posed on the discrete geometry (data from fields at its points): order 6
  Poisson on CG3, CG4 and CG5 interpolants of the perturbed box gives the
  same errors (5.6 to 6.0 over 12-24-48 cells). The degree limits how well
  the grid represents a given domain: points `O(h^{r+1})`, cell measures
  faster (annulus: 4.0 for degree 2, 6.0 for degree 3, round-off from
  degree 4 on 8 cells). The docs say this instead of a cap at `r + 1`.

**As built, step 3** (branch `claude/mgd-cross-paired-star`, stacked on
step 2):

- `src/stag/cross_pairing.*`: `P_ij = int W~_i ^ W_j` by host COO assembly
  (global indices), block diagonal over strata, tensor product of the 1D
  cross matrices integrated exactly on the common refinement of the two
  node sets; `P^T` with the dual wall functions as natural-data columns.
  `src/operators/cross_matrix.hpp` wraps it as an operator.
- `HodgeStar` with `CrossPaired`: the Mass star of the metric side
  composed with `P` (four modes: metric primal/dual x forward/inverse); the
  results' natural data enter through the wall columns (E.4).
  `assemble()` throws; `mass()` is the metric side's Mass star;
  `cross_pairing()` is `P` from the primal-hosted space to the dual-hosted
  one. `CrossPairing` (pairing.hpp) is `sum_i s_i (P a)_i b~_i`, computed
  as `sum_j s_j a_j (P^T b~)_j` so that natural data of `b~` count.
  `InnerProduct` and `mass(space, scheme)` use the metric side's mass
  matrix and throw `TypeError` on the other side.
- Deviation from F.3: `P` is an assembled matrix and its solves are GMRES +
  Jacobi on it (`inverse_solver`); the matrix-free application and the
  exact per-axis banded solves move to step 4 with the other tensor-product
  fast paths.
- Measured (`test_mgd_cross.cpp`): 1D star of the de Rham map against the
  de Rham map of the star, periodic 2 / 4 / 6 or better (half the cases
  superconverge by 2); bounded, the wall rows give 1.0-1.3 at order 2
  (merged wall functions), 3.8-4.2 at order 4 and 4.0-6.6 at order 6.
  The closer look at the order-4 wall rows (C, finding 4): with the
  natural-data wall rule they converge at 4, not at 3 as the 1D study had.
  Dual-hosted Poisson (metric either side): 4.4-5.0 / 6.5-6.9 on bounded
  layouts, 3.8-3.9 / 5.45-5.5 on the perturbed map.
- Primal-hosted Poisson with Dirichlet data in the nested form is first
  order at orders 4 and 6 (0.9-1.2): the essential rows drop wall rows of a
  system that holds after multiplying by `P^T`, and the metric-side star
  lacks its result's natural data. Multiplied by `P^T` it is the Mass FE
  system exactly (`BlockFormIsTheMassSystem`), which is the documented
  route (G.3); `examples/mgd_cross_paired_poisson` solves the mixed form
  that way and moves `u` to the cell centres with the star (4.1; the Mass
  star 1.0).
- Order 2 on bounded grids: the merged dual wall functions break the
  commuting identity next to walls, so the codifferential is not the FE
  adjoint there. Fixed after step 3 on Chris's ask (2026-12-09): the
  cross-paired star of order 2 reads natural data at the dual wall nodes,
  in its cross pairing and in the dual mass matrix of the metric side
  (both must use the same dual basis: with natural data in `P` alone the
  dual-metric star rows are `O(1)` off), while the order-2 `Mass` star
  keeps the merge (decision 3). Its `mass()`, `InnerProduct` and
  `mass(space, scheme)` use that natural-data mass. The adjointness and
  block-form checks run at order 2 on bounded grids; dual-hosted Poisson
  at order 2 went from 1.2-2.0 to 1.8-2.1; the star's wall rows stay
  first order (the Whitney cross pairing).
- Found while writing the example: the mixed Poisson examples
  (`mixed_poisson`, `curvilinear_mixed_poisson`) solved for `-u`
  (`d^dagger s1 u = s0 delta u`, so the right-hand side is `-s1 f`); their
  absolute error check passed because `2|u|` also scales as `h^2`. Fixed,
  with the check raised to the cell-integral rate (4).

**As built, step 4a** (branch `claude/mgd-performance`; Chris split step 4
into 4a host speed-ups, 4b Kokkos sum-factorized kernel and matrix-free
`M`, 4c distributed tensor solves, 2026-12-09):

- Baseline (3D 16^3, one core, release): over half of the build time was
  global index lookups and one COO entry per cell pair. `GlobalIndex` is
  now table driven (no search with one rank per axis) and the mass matrix
  is summed per row into dense blocks over the exact 1D band widths, so
  each nonzero gives one COO entry.
- Rectilinear without a material: rows are Kronecker products of the 1D
  bands (`axis_mass_entries`); the cell loop runs only for cells with
  natural-data columns. A constant per-axis material still takes the cell
  loop (not worth a path of its own yet).
- Mapped grids: cell integrals sum-factorized per stratum pair, axis by
  axis (host code; the Kokkos kernel is 4b).
- Exact solves (`detail::TensorSolve`, `src/stag/tensor_solve.*`): one 1D
  LU per grid line (band with partial pivoting; periodic wrapped bands as
  band plus dense border with a Schur complement; dense when `n <= 4` band
  widths). Used on one rank with the default `inverse_solver` for the Mass
  inverse (rectilinear, no material) and for the cross pairing (every
  geometry, `P` is metric free). The 1D factors as CG preconditioner on
  mapped grids (F.5) is not done: TODO.md.
- `CellMass::assemble` copies its matrix instead of rebuilding it.
- `benchmarks/hodge_star_benchmark` and a benchmark section in the
  performance page (tables before/after). 2D 128^2 order 4 1-forms: build
  1.49 -> 0.20 s, inverse build 2.66 s -> 1 ms, inverse apply 21.7 ->
  2.1 ms; 3D 16^3 order 6 0-forms: build 64 -> 0.40 s. At order 2 the CG
  solve stays slightly faster than the exact one (0.6 vs 1.3 ms in 2D).
- Found: `DMStagGetNumRanks` leaves the counts of missing axes unset, so
  the "one rank per axis" check must read only existing axes (the exact
  solves were off in 1D and 2D before that).

**As built, step 4b** (branch `claude/mgd-kokkos-kernel`):

- Assembly kernel (`sf_accumulate` in `src/stag/galerkin.cpp`): one Kokkos
  team per cell, level-1 scratch for the per-axis tables, the partial
  contractions and the local matrix of the cell. Cells are coloured per
  axis (greedy 1D colouring on the owned dof rows; the colour of a cell is
  the tuple of its axis colours), one launch per colour, so the kernel
  needs no atomics. The local matrix is written row by row into the
  per-row accumulators (one View with a host mirror). Per-entry atomics
  and scattered writes had made the first kernel slower than the host
  loop.
- Metric and material factors (`K`) per point and stratum pair are
  computed on the host in chunks of about 65 000 points (the Jacobian in
  batches of 2 048 points: the finite-difference Jacobian of
  `AnalyticGeometry` is cache sensitive), the per-point formula in a host
  `parallel_reduce`, the user callbacks serially. The COO count and fill
  run in host parallel loops. Only cells with natural-data functions stay
  on the host, for their boundary columns only. Degree up to 5 (6 local
  functions per axis).
- Matrix-free (`HodgeOptions::matrix_free`; removed again in
  `plans/TODO-remaining-stencil-pieces.md`, section E; opt-in: Chris chose
  "assembled by default" on a card, 2026-12-10): `GalerkinMassKernel`
  keeps `K`, the tables and the coloured owned source cells. Apply:
  gather from the local vector, interpolate per stratum by three
  contractions, apply `K`, integrate back, scatter, `DMLocalToGlobal`
  with `ADD_VALUES`; the transpose swaps where the signs go (`M`
  symmetric). Diagonal by the same kernel (Jacobi for the CG inverse,
  `SidesDiagonal` maps between the two side spaces). The ghost layers
  must cover the functions of the owned cells (stencil width order + 1),
  else `TypeError`. `assemble()` assembles through the kernel above.
- Timings (wavy map, Release, 1 thread): 3D 16^3 1-forms build order 4
  4.6 -> 3.7 s (2.9 s on 4 threads), order 6 39 -> 24-27 s (13 s on 4
  threads); matrix-free builds 1.5 s / 3.0 s, applies 79 ms / 0.19-0.26 s
  against 13 ms / 50 ms assembled. Moving the apply's tables into scratch
  made it slower (tried, reverted).

**As built, step 4c** (branch `claude/mgd-distributed-tensor-solve`,
stacked on 4b):

- `TensorSolve` no longer needs every axis on one rank. Along a split
  axis, the ranks of a grid line (`MPI_Comm_split` by the rank grid
  coordinates of the other axes) swap pencils with one `MPI_Alltoallv`,
  so that each holds whole lines for a contiguous share of the transverse
  points, solve them with the 1D factor of the whole axis, and swap back.
  Two all-to-alls per split axis, component and stratum. The extents of
  the ranks on each line are gathered once at construction, and the 1D
  factor sizes are checked against their sum.
- 4 ranks, 3D 24^3 order 4 1-forms: inverse build 422 -> 2 ms, inverse
  apply 96 -> 1.5 ms (CG with Jacobi -> exact); 2D order 6: 36 -> 1.3 ms.
- Tests: `MgdFastPaths.DistributedTensorSolve` (random banded factors,
  wrapped on periodic axes, against the Kronecker matrix assembled with
  global indices, 1D-3D, unequal cell counts, both directions) and the
  Krylov comparison extended to 3D.

**As built, step 5** (branch `claude/mgd-boundary-star-proxy`, stacked
on 4c):

- `BoundaryHodgeStar` with `HodgeOptions::mgd(order)`: on each boundary
  face the MGD mass matrix of the face as an (n-1)-D grid (edge functions
  along the tangential axes the boundary cell spans, nodal functions
  along the others) with the surface metric, summed over the faces a cell
  lies in (`src/stag/boundary_star.cpp`, host COO with global indices).
  Sparse SPD from primal-hosted boundary forms in every degree, the top one
  included (diagonal only in 1D); degree 1 equals the Whitney boundary
  star entry by entry. Deviation from G.1: both variants give the mass
  form. A cross-paired face star needs natural data at the face ends (box
  edges and corners), which boundary spaces cannot hold (the same
  obstacle as the collocation boundary star); open in `TODO.md`.
- `ProxyReconstruction::create(space, kind, at, order)` and
  `reconstruct_proxy(..., order)` (C++ and Python), order 2 (default), 4
  or 6. Deviation from G.2: an `order` argument in place of
  `ProxyOptions::basis`, matching `HodgeOptions`. The MGD reconstruction is
  evaluated at the target point (two pieces averaged on breakpoints);
  extended dual wall nodes extrapolate at degree p, so no natural data are
  needed.
- Measured: boundary energies on curved sides 3.5-3.9 (order 4, 48-192
  cells) and 6.1 (order 6), perimeter exact; unit-cube face energies
  3.4-3.7 (order 4, 16-32 cells) and 6.1 (order 6). Proxy: exact for
  degree order - 2; periodic full order; next to walls p + 1 for 0-forms
  and p for the other degrees (G.2 expected p + 1 everywhere; the edge
  functions reproduce degree p - 1 only).

## J. Decisions

Chris decided these in the project thread and in his review of this plan
on 2026-12-08:

- **Start:** after the curvilinear plan has landed.
- **Variants:** the mass matrix is the default Galerkin star; the
  cross-paired star (a solve in each direction, exactly symmetric in the
  cross pairing, cell integrals on both grids) is a selectable variant
  (D.2); reconstruct and integrate is dropped, because Hodge stars need to
  be symmetric (D.4).

1. **The basis:** B is correct. References: the two Eldred and Le Roux
   papers cited in B. At boundaries the basis uses the extrapolation
   closure of B.3 (shifted stencils, no ghost dofs).
2. **API:** as in E.1 (`order` and `GalerkinVariant { Mass, CrossPaired }`
   on `HodgeScheme::Galerkin`, `order` default 0 = the scheme's default,
   `HodgeOptions::mgd()`).
3. **The dual basis at walls:** reads natural boundary data at orders 4
   and 6; order 2 keeps the Whitney merge (revised by Chris on 2026-12-08
   during step 1, decision card: with the wall node as natural data the
   first interior dual node's function covers only 3/4 of its primal cell
   in 1D, so the wall rows of a dual-sourced star are `O(1)` off cell
   integrals, not `O(h^2)` as E.4 and D.1 said, and order 2 gains nothing
   measurable from it). Exception, decided by Chris on 2026-12-09 ("fix
   the commuting identity at order 2"): the cross-paired star of order 2
   reads natural data, so that its cross pairing commutes with `d`.
4. **Pairing and inner product with the cross-paired star:** the inner
   product goes through `mass()` (`a^T D M a`), and a `CrossPairing`
   operator is added next to the cell-by-cell `TopologicalPairing`, which
   stays the default pairing everywhere else.
5. **Orders:** 2, 4 and 6. Order 8 is likely too expensive for actual use
   and can be added later if needed.
6. **Default `sparse_from`:** `Primal` for every pair, both variants.
7. **Orders and the geometry's accuracy:** add CG coordinates with enough
   accuracy: `PolynomialGeometry` gains degrees 4 and 5 (E.5, G.9).
8. **Barycentric dual vertices** at order 4 or 6 where the dual basis is
   used: `TypeError`.
9. **Assembly indices:** global COO indices for assembled matrices; the
   matrix-free kernels need the stencil width they reach.
10. **MGD `ProxyReconstruction`:** included, in the last step.
11. **Test budget:** identities in CTest everywhere on small grids, 1D and
    2D rates in CTest, 3D rate tables in a separate convergence
    executable.
