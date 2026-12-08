# Plan: high-order Galerkin Hodge stars from the mimetic Galerkin difference basis

This file is a plan, not documentation. It describes what to change, how
the changes build on the code that will exist when the work starts, how
they are tested and documented, and the questions for Chris (section J,
each with a suggested default). When the work is done this file is
deleted and the matching items of `TODO.md` are removed or narrowed.

Scope, as requested: a Galerkin Hodge star that uses the **mimetic
Galerkin difference (MGD) basis** in place of the lowest-order Whitney
basis. At the lowest order the two bases are the same, so the Whitney
basis of the existing `HodgeScheme::Galerkin` star is the order-2 member of
the family; orders 4 and 6 are new. The star keeps everything the Galerkin
star has now: both directions of each primal-dual pair with the user
choosing the side that carries the metric (`HodgeOptions::sparse_from`),
Krylov solves, rectilinear and mapped geometries, scalar and tensor
materials.

Revised on 2026-12-08 after Chris's review comment: the dual grid is also
a tensor-product, topologically structured grid, so it gets its own MGD
basis and its cochains stay de Rham cochains (integrals over dual cells),
instead of holding moments against the primal basis (section D). The
moment reading of the first draft stays as an option.

Starting point: the work starts once `TODO-curvilinear-geometry.md` has
fully landed, so this plan assumes its eight steps are in (the three
low-order stars, curved boundary stars with full tensor materials, the
mixed-form solver route, extrusion on mapped grids), and also the shifted
wall layouts of `TODO-sbp-wall-layout.md` (`AxisLayout`). It does not
depend on anything else.

Contents

- A. What exists when the work starts
- B. The MGD basis
- C. What a 1D study measured
- D. Both complexes as de Rham grids
- E. The star
- F. Implementation
- G. Everything else
- H. Tests
- I. Documentation and order of work
- J. Open questions, with suggested defaults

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
- At `p = 1` every function is the existing Whitney function, so with
  the moment reading (D.3) the order-2 star is the current Galerkin star
  (to round-off; the wall rule of E.4 is the only place where a choice
  could make them differ).
- The mass matrix of any basis is a Gram matrix, so it is **symmetric
  positive definite whatever the wall treatment**: high order at walls
  needs no closure design (contrast with the SBP work on `HighOrder`).

## C. What a 1D study measured

Scripts in the project files (`mgd-study/`: `mgd1d.py`, `dual1d.py`,
`dual_primalsparse.py`, `layouts1d.py`, `derham_dual.py`,
`derham_poisson.py`); none of this is library code. Order = `p + 1`.
Rates are max-norm rates over `N = 16` to 128 or 256.

**The basis and the mass matrices**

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

**Dual side read as moments** (`M a`, the current Galerkin star, D.3)

| Check | p = 1 | p = 3 | p = 5 |
|---|---|---|---|
| `M R u` against the moments `int W_i u` (periodic) | 2 | 4 | 6 |
| `M0 R0 u` against dual-cell integrals / `M1 R1 u` against dual-vertex values | 2 / 2 | 2 / 2 | 2 / 2 |
| Dual-hosted Poisson, moment data, error in moments | 2 | 6+ | 7 |
| Same, data as point values at dual vertices | 2 | 2 | 2 |
| Dual-sourced direction, wall functions merged (now) / reading natural data | 2 / 2 | 2 / 4 | 2 / 6 |

**Both complexes as de Rham grids** (Petrov-Galerkin star
`b = P^{-T} M a`, D.1)

| Check | p = 1 | p = 3 | p = 5 |
|---|---|---|---|
| Cross pairing `P` condition number (`N`-independent) | 2.0 | 1.7 to 2.3 | 1.7 to 3.5 |
| Commuting identity `P0^T dual_d = -d^T P1^T` | round-off | round-off | round-off |
| `k = 0` source: star against dual-cell integrals, periodic | 4 | 8 | round-off by N = 32 |
| `k = 1` source: star against dual-vertex values, periodic | 2 | 6 | 10 |
| Same two, bounded (worst cell, next to a wall) | 1 / 2 | 2.9 / 2.9 | 6 / 6 |
| Same two, bounded, middle half of the domain | 4 / 2 | round-off by N = 128 / 6 | round-off by N = 64 |
| Symmetric as a matrix (relative asymmetry, bounded) | yes | 0.26 | 0.37 |
| Dual-hosted Poisson, point-value data, result's wall data supplied | 2 | 4 | 6 |
| Same, result's wall data taken as zero | 2 | 2 | 2 |

Findings that shape the plan:

1. With one MGD basis per complex, **both complexes carry de Rham
   cochains** and the star maps between them to high order (superconvergent
   away from walls). That is Chris's suggestion of 2026-12-08, and it
   removes the moment-side caveats of the first draft of this plan. It is
   the suggested default (D, J.3).
2. Its price is that neither direction is a sparse matrix (each is one
   solve, with the metric-free pairing `P` or with a mass matrix), and that
   the star is symmetric in the finite element pairing, not as a matrix
   next to walls (J.4).
3. High order holds **up to the walls** on every layout and on mapped
   grids, given natural boundary data for the dual basis at walls (E.4).
   The `p = 3` wall rows of the star itself reach only about 3 in the max
   norm; Poisson is still order 4 (looked at again in step 2).

## D. Both complexes as de Rham grids

### D.1 The construction

The dual grid is a tensor-product, topologically structured grid like the
primal one, so it gets its own MGD basis `W~`: nodes at the dual vertices
(reference cell centres) plus, along bounded axes, the wall vertices as the
nodes of the extended boundary cells (natural data, E.4). Dual cochains
stay what they are now, integrals over dual cells, and `W~` reconstructs
them, with `d~ Pi~ = Pi~ d~`.

- **Cross pairing** (metric free): for primal `k`-cells `i, j`,
  `(P_k)_{ij} = int W~_i ^ W_j`, the dual `(n-k)`-basis function of the
  dual cell crossing `i` wedged with the primal `k`-basis function of
  `j`, with the orientation signs of the pairing. It is the discrete
  version of `int alpha ^ beta~`. In reference coordinates it is the
  tensor product of 1D cross matrices (`int e~ phi` and `int phi~ e` per
  axis), so it is the same on every map and cheap to apply and to invert
  (1D banded factorizations per axis). Sparse, condition number about 2.
- **Star, primal metric** (`sparse_from Primal`): `star a = b` with
  `P_k^T b = D M_k a`, that is `star = P^{-T} D M`: the reconstruction of
  `b` tested against every primal basis function equals
  `(W_j, w star Pi a)`. Inverse direction: `M^{-1} D P^T`.
- **Star, dual metric** (`sparse_from Dual`): `star = D M~^{-1} P`, the
  `L^2` projection of `star Pi a` onto the dual space, with `M~` the dual
  mass matrix. Inverse direction: `P^{-1} M~ D`.

So `sparse_from` keeps its meaning of choosing the complex whose mass
matrix carries the metric and the material; the other complex enters only
through `P`.

### D.2 Identities and what they buy

- `star star = (-1)^{k(n-k)}` by construction (each direction is the
  other's inverse).
- `P_k^T d~ = +- d^T P_{k+1}^T` exactly (both bases commute with `d`;
  checked to round-off in the study). Hence
  `star^{-1} d~ star = +- M^{-1} d^T M`: the codifferential is exactly the
  finite element adjoint of `d`, primal-hosted problems give the same
  solutions as with the moment reading, and
  `<a, a>_star = a^T D M a` is the finite element energy.
- Dual cochains are high-order dual de Rham maps. Data for dual-hosted
  forms are ordinary de Rham maps (the study: dual-hosted Poisson with
  point data at order 4 and 6). The interior product, Lie derivative,
  `ProxyReconstruction`, natural boundary data and the boundary star read
  dual cochains as integrals, as they do now. No moment map is needed.

### D.3 What it costs, and the moment reading kept as an option

- **No sparse direction.** Each direction is one solve: with `P` (metric
  free, tensor-product exact solve on the reference grid, or CG/GMRES with
  a condition number of about 2) and with `M` (CG with Jacobi, as now).
  `assemble()` throws in both directions. Block and mixed formulations
  get the sparse pieces instead: `HodgeStar::mass()` (`D M` or `D M~`) and
  `HodgeStar::cross_pairing()` (`P`), so `[D M, d^T P^T ...]` systems stay
  sparse.
- **Symmetry.** `P^T star = D M` is symmetric positive definite up to
  the signs: the star is self-adjoint and positive in the finite element
  pairing `<a, b~>_P = a^T P^T b~` (`~ int Pi a ^ Pi~ b~`). Under the
  identity pairing of DecLib++ (`sum a_i b~_i`) it is symmetric on
  periodic uniform grids and at `p = 1`, but not next to walls at
  `p >= 3` (relative asymmetry about 0.3 in 1D). Every identity above still
  holds; whether that is acceptable is J.4.
- **Natural data in both directions.** The dual basis at walls reads the
  natural data of the extended boundary cells (E.4), and the inverse of a
  direction that reads them needs the natural data of its result. The
  study: dual-hosted Poisson is order 2 when the result's wall data are
  taken as zero, and 4 / 6 when they are supplied.
- **Different from today at order 2.** At `p = 1` the de Rham reading is
  `P^{-T} D M`, not the current `D M`; it is more accurate (periodic
  `k = 0`: dual-cell integrals at order 4 instead of 2), but it changes the
  existing star.

The **moment reading** (the current Galerkin star, generalized to MGD) stays
available as `GalerkinDual::Moments`: `star = D M` (sparse) and `M^{-1} D`,
symmetric as a matrix, with the range of the sparse direction holding
moments `s_i int W_i ^ beta` instead of dual-cell integrals. Moments differ
from dual-cell integrals by `O(h^2)` (more next to walls), so with it data
on that side come from a moment map
(`galerkin_moments(space, options, components)`) and the operators that
read cochains as integrals are only second order on that side (documented).
For `k = 0` sources the moments agree with `|dual cell| * point value` to
order `p + 1`, PAM's `Pam` target.

## E. The star

### E.1 Options and API

Suggested (J.2, J.3): the MGD star is `HodgeScheme::Galerkin` with an order
and a reading of the dual side.

```cpp
enum class GalerkinDual { DeRham, Moments };
struct HodgeOptions {
    HodgeScheme scheme = HodgeScheme::Diagonal;
    int order = 0;  // 0: the scheme's default (HighOrder 4, Galerkin 2)
    GalerkinDual galerkin_dual = GalerkinDual::DeRham;
    ...
    static HodgeOptions galerkin(int quadrature_points = 0, int order = 2,
                                 GalerkinDual dual = GalerkinDual::DeRham);
    static HodgeOptions mgd(int order = 4, GalerkinDual dual = GalerkinDual::DeRham);
};
```

- `order` 2, 4, 6 for `Galerkin` (`p = 1, 3, 5`); other values throw
  `TypeError` (J.7 on order 8). The default of `order` becomes 0, meaning
  "the scheme's default", so `HighOrder` keeps order 4.
- `sparse_from`: unchanged in form, `Primal` for every pair by default for
  the Galerkin scheme (J.8). With `DeRham` it picks the complex whose mass
  matrix carries the metric (D.1); with `Moments` it picks the sparse
  direction, as now.
- Python mirrors: `GalerkinDual`, `HodgeOptions.galerkin(...)`,
  `HodgeOptions.mgd(...)`.

### E.2 Directions and solves

| Reading | `sparse_from Primal`: primal to dual | dual to primal |
|---|---|---|
| `DeRham` | `P^{-T} D M` (solve with `P`) | `M^{-1} D P^T` (solve with `M`) |
| `Moments` | `D M` (sparse) | `M^{-1} D` (solve with `M`) |

With `sparse_from Dual`, swap the complexes (`D M~^{-1} P` and
`P^{-1} M~ D` for `DeRham`). Solves with `M` use CG with Jacobi of the
reciprocal material, as now. The study's condition numbers do not grow with
`N` (2.5 to 16 for `M` in 1D, the product of the per-axis numbers in `n`
dimensions; about 2 for `P`), so the iteration counts stay bounded. Solves
with `P` are exact tensor-product banded solves on the reference grid
(`P` has no metric), with a Krylov fallback where the factorization is not
available (distributed axes, F.4). A tensor-product preconditioner for `M`
(the rectilinear factors, exact without a material) is in F.4.

### E.3 Degrees, layouts, minimum sizes

- Every degree `k = 0..n`, in 1 to 3 dimensions, both grid mappings, both
  orientations, bundle-valued forms (componentwise), the 2D
  1-form/`(n-1)`-form readings (`FieldKind`) as for Whitney.
- Rectilinear grids: the nodes are the actual vertex positions of the
  axis, so every `AxisLayout` works (Lagrange interpolation on the
  non-uniform nodes next to walls; the study measured full order on
  `UniformDual`). Periodic axes are uniform.
- An axis needs at least `p + 1` cells, so the stencils have distinct
  nodes on both complexes. Fewer throws `TypeError` when the star is built.
- At `k = n` the MGD mass matrix is not diagonal for `p >= 3`
  (`e (x) e (x) e`, half-bandwidth `p - 1` per axis), unlike Whitney.

### E.4 Walls

- **Primal basis:** the wall vertices are dofs (essential conditions as
  constrained dofs, unchanged); stencils shift inward; no extended cells.
  Full order in the study (Dirichlet and Neumann).
- **Dual basis** (used by the `DeRham` reading in both directions, and by a
  dual-sourced `Moments` direction): the dual node set along a bounded axis
  is the wall vertex, the reference centres and the other wall vertex,
  with half cells at the walls. The functions of the extended boundary
  cells (on the walls) are not dofs. Two rules (J.5):
  - **Read natural data** (suggested): keep them as columns that read the
    values of the extended boundary cells, like `d` does. The operator is
    affine; its matrices hold the linear part and `boundary_lift` gives the
    rest. The inverse of such a direction needs the natural data of its
    result: an overload takes them (`apply(x, y, result_boundary)`), and
    without them they are zero. Problems with inhomogeneous wall data on
    the dual side pass them, or are posed in weak form (multiplied by the
    star that reads them). Full order in the study.
  - **Merge** (what the Whitney star does now): fold them into the inner
    functions by extrapolation. Linear, but second order next to the wall
    at every `p` (study: 2, 2, 2 for every extrapolation degree tried).

### E.5 Mapped geometries

- Both bases live on the reference grid, as Whitney does, so every mapped
  geometry works, orthogonal or not. `P` is the same as on the reference
  grid (the wedge pairing pulls back without the metric); only the mass
  matrices see the map.
- Accuracy is capped by the geometry: CG coordinates of degree `r`
  represent the domain to `O(h^{r+1})`, so order 6 needs an analytic map
  and degree 3 coordinates give at most order 4. Suggested (J.9): allow
  every order on every map and document the cap with measured rates.
- Barycentric dual vertices: the dual basis lives on the images of the
  reference dual boxes while the dual cochains integrate over barycentric
  cells, an `O(h^2)` mismatch that defeats orders 4 and 6. Suggested
  (J.10): `TypeError` at order 4 or 6 with `DualPlacement::Barycentric`
  for the `DeRham` reading and for a dual-sourced `Moments` direction.

### E.6 Materials and quadrature

- Scalar, diagonal and full tensor materials inside the mass matrix of the
  metric side, exactly as for Whitney; piecewise-constant materials per
  primal n-cell keep their pieces (the primal basis is polynomial per
  primal cell, the dual basis per dual cell split at primal planes). Smooth
  materials keep the order. A material discontinuous across cell faces
  limits the order, as for any Galerkin method. `P` never sees the
  material.
- Default Gauss points per axis per piece: `p + 1` on rectilinear
  geometries (exact without a material), `p + 1 + r` for CG coordinates of
  degree `r`, `p + 4` for an analytic map. At `p = 1` these are the current
  defaults (2, `r + 2`, 5). `P` is integrated exactly with `p + 1` points
  on the common refinement of the two grids.

## F. Implementation

### F.1 Per-axis basis tables

A new internal header `src/stag/mgd_basis.hpp`: for one axis, a complex
(primal or dual), the axis grid (or the reference grid of a mapped
geometry) and `p`, an `AxisBasis` that returns, for a cell and a point in
it, the global node indices and values of the nonzero `phi` (`p + 1` of
them) and `e` (`p` of them), with periodic wrapping, inward stencils at
walls and, for the dual complex, the extended boundary nodes flagged (E.4).
Plain data, copyable to the device. At `p = 1` it returns exactly the
Whitney coefficients of `galerkin.cpp`. It also builds the 1D cross
matrices (`int e~_i phi_j`, `int phi~_i e_j`) on the common refinement of
the two node sets, which give `P` by tensor products.

### F.2 Generalizing `galerkin_star`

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
  Whitney star (width 1), although its rows reach `p` cells away (J.11).
- Columns of extended boundary cells go to a second COO matrix that
  `apply` multiplies by the ghost values (natural data).
- New: assembly of `P` (and its boundary columns) from the 1D cross
  matrices, and an `apply`/`solve` for it as a tensor product of 1D banded
  operators where each axis is local, with a Krylov fallback.

### F.3 Cost

Nonzeros per row of `M`, 3D, rectilinear (components decoupled):

| Degree | order 2 | order 4 | order 6 |
|---|---|---|---|
| `k = 0` | 27 | 343 | 1331 |
| `k = 1` (per component) | 9 | 245 | 1089 |
| `k = 2` (per component) | 3 | 175 | 891 |
| `k = 3` | 1 | 125 | 729 |

On mapped grids the components of 1- and 2-forms couple (about 3x more).
`P` has about as many nonzeros per row as `M` but is a tensor product, so
it never needs to be stored as a 3D matrix. The naive cell loop for `M`
costs `O((p+1)^{3n})` per cell. That is fine at order 4, but at order 6 in
3D it is minutes on the host for `32^3` cells, and the matrix is several
hundred MB.

### F.4 Fast paths (later step)

- **Rectilinear without a material** (or with a material constant per
  axis): `M` is the Kronecker product of 1D mass matrices, assembled
  directly, and its inverse is a tensor-product banded solve (exact, no
  Krylov). The same 1D factors precondition the CG solve with `M` on
  mapped grids.
- **Tensor-product solves across ranks** for `P` (and `M` on rectilinear
  grids): per-axis banded solves need the axis on one rank or a
  distributed banded solver (a gather per pencil, or parallel cyclic
  reduction). Until then the Krylov fallback.
- **Sum factorization** of the cell integrals (per-axis contractions,
  `O((p+1)^{n+1})` per cell), as a Kokkos kernel.
- **Matrix-free application** of `M` by the same kernel, with its
  transpose (symmetric up to signs, so the forward kernel with the signs
  moved), as `AGENTS.md` asks for operators whose action is matrix free.
  Needs ghost width `p`, so it is chosen only when the topology's stencil
  width allows it, and assembly stays available.

## G. Everything else

1. **Boundary star:** the curvilinear plan's Galerkin `BoundaryHodgeStar`
   (Whitney forms on boundary faces) gets the MGD bases on the boundary
   grid and its dual with the same `AxisBasis` tables, so natural data can
   be converted at high order.
2. **Proxy reconstruction:** optional `ProxyReconstruction` with the MGD
   bases (`ProxyOptions::basis`), giving point values of primal- and
   (with `DeRham`) dual-hosted forms to order `p + 1` for output and
   `declib.post`. Suggested in J.12.
3. **Solvers:** `codifferential` and `hodge_laplacian` keep using the
   solves matrix free. The weak/mixed route of the curvilinear plan uses
   `HodgeStar::mass()` and `cross_pairing()` as sparse blocks. With
   `Moments`, right-hand sides on the moment side come from the moment map.
4. **Interior product, Lie derivative, `SkewLieDerivative`:** unchanged.
   The skew form keeps requiring a diagonal star. With `Moments`, their use
   on moment-side forms is documented as second order.
5. **Checkpointing:** nothing to store (options are not saved). Forms keep
   their cochain values.
6. **`HighOrder` and MGD side by side:** both stay. `HighOrder` is a
   narrow stencil on rectilinear grids, of the point-value (`Pam`) or
   cell-integral (`Full`) kind, and needs the shifted layouts for better
   wall order. MGD is wider, high order everywhere including walls and
   mapped grids, with materials. A comparison table goes in the docs.
7. **DMPlex:** out of scope (tensor-product construction). Recorded in
   `TODO.md`.

## H. Tests

Same rules as always: dimensions 1 to 3, both grid mappings, both
orientations, periodic and bounded axes, at least 4 cells per axis (and
`p + 1`), 1, 2 and 4 ranks.

1. **Basis tables** (`AxisBasis`): histopolation, interpolation, partition
   of unity, polynomial reproduction to degree `p` / `p - 1`, `d` of the
   reconstruction equals the reconstruction of `d`, on every layout and
   both complexes; `p = 1` equals the Whitney coefficients.
2. **Order 2 regression:** the order-2 `Moments` matrices equal the
   current Galerkin star to round-off on every geometry kind (except next
   to walls if J.5 switches the rule, where the new expected values are
   checked instead).
3. **Identities**, both readings, orders 2, 4 and 6, both `sparse_from`
   choices: `D M` symmetric positive definite up to signs, `P^T star = D M`
   (`DeRham`), the commuting identity `P_k^T d~ = +- d^T P_{k+1}^T`,
   `star star = +-1`, codifferential adjointness, apply / transpose
   agreement, `mass()` and `cross_pairing()` assembled against their
   action, capability contract (`tests/test_contract.cpp`).
4. **Tensor-product paths** (exact `P` solve, Kronecker `M`) equal the
   general ones.
5. **Convergence:** `DeRham`: star of the primal de Rham map against the
   dual de Rham map of the continuum star (and back); `Moments`: against
   the moment map. Pairing consistency. Hodge Laplacian and Poisson,
   primal- and dual-hosted, essential and natural conditions (with the
   result's wall data, E.4), on periodic and bounded grids (all four
   layouts), the curvilinear maps of `tests/mapped_common.hpp` (analytic
   for order 6, CG 3 for order 4). Rates recorded in the docs.
6. **Materials:** a constant tensor reproduces a linear change of
   variables; a smooth material keeps the order.
7. **Python:** mirrors, both readings, one convergence check.
8. **Runtime:** the C++ suite already takes about 18 minutes, and order-6
   matrices in 3D are large, so the identity tests run on small grids and
   the 3D convergence tables move to a convergence executable (like
   `declib_interior_convergence`), with 1D and 2D rates in CTest (J.13).

## I. Documentation and order of work

Documentation as `AGENTS.md` asks, in each step's pull request:
`linear-operators.rst` (the Galerkin section becomes "Galerkin Hodge
stars: Whitney and MGD bases": both bases, the cross pairing, the two
readings, walls, orders, measured rates, the `HighOrder` comparison table),
a figure of the 1D `phi` and `e` functions for `p = 1, 3, 5` on the primal
and dual grids in `make_figures.py`, `pairings.rst` (the finite element
pairing `P` and the inner product from the star), `boundary-conditions.rst`
(dual basis at walls, natural data of results), `solvers.rst` (sparse
blocks for mixed forms), README status list, `testing.rst`,
`architecture.rst`.

Each step is its own pull request on a new branch, started on Chris's go:

1. **Basis and mass matrices.** `AxisBasis` (F.1), `HodgeOptions` order
   plumbing (E.1), generalized `galerkin_star` with global column indices
   and natural-data columns (F.2), the `Moments` reading in both
   directions on every geometry and material; H.1 to H.3 (for `Moments`),
   H.6, Python, docs of the definition.
2. **Cross pairing and the de Rham reading.** `P` from the 1D cross
   matrices with exact tensor-product solves and the Krylov fallback,
   `GalerkinDual::DeRham` in both directions, results' natural data,
   `mass()` / `cross_pairing()`, the moment map if `Moments` stays; H.3 to
   H.5, H.7, documented rates; a closer look at the `p = 3` wall rows of
   the star (C, finding 3).
3. **Performance.** Kronecker fast path and tensor-product solves for `M`
   on rectilinear grids, distributed tensor-product solves, sum-factorized
   Kokkos kernel, matrix-free application where the stencil width allows
   (F.4); a benchmark entry in `performance-portability.rst`.
4. **Boundary star and reconstruction.** MGD `BoundaryHodgeStar` (G.1) and,
   if wanted, MGD `ProxyReconstruction` (G.2). Delete this file and update
   `TODO.md`.

## J. Open questions, with suggested defaults

1. **The basis.** Is the MGD basis the one in B (Galerkin difference nodal
   functions of odd degree, edge functions `e_j = -sum_{l<=j} phi_l'`,
   inward-shifted stencils at walls)? Which paper should the docs cite
   for MGD? *Default: B as written, citing Banks and Hagstrom (2016) for
   Galerkin differences and Gerritsma for edge functions, plus the MGD
   reference you give.*
2. **API.** An `order` on `HodgeScheme::Galerkin` (with the `order`
   default changed to 0 = scheme default, and `HodgeOptions::mgd()`), or a
   separate `HodgeScheme::MimeticGalerkinDifference`? *Default: order on
   `Galerkin`.*
3. **Reading of the dual side.** `DeRham` (your suggestion: both complexes
   de Rham grids) as the default at every order, which changes the
   existing order-2 star; `DeRham` only at orders 4 and 6 with today's
   `Moments` kept at order 2; or `DeRham` only, dropping `Moments`?
   *Default: `DeRham` at every order, `Moments` kept as an option.*
4. **Symmetry of the `DeRham` star.** It is symmetric positive definite in
   the finite element pairing (`P^T star = D M`) and every DEC identity
   holds, but it is not a symmetric matrix next to walls at orders 4 and 6.
   Acceptable? *Default: yes, documented; `Moments` remains for anyone who
   needs a symmetric matrix.*
5. **Dual basis at walls.** Read natural boundary data (affine, full order,
   results' natural data passed to the inverse) or merge (linear, order 2
   at walls)? Should the order-2 star switch too? *Default: read natural
   data at every order, one rule.*
6. **Moment map** (only with `Moments`): a free function
   `galerkin_moments(space, options, components)`? *Default: yes, mirrored
   in Python.*
7. **Orders.** 2, 4, 6 only, or also 8 (`p = 7`, 3375 nonzeros per 0-form
   row in 3D)? *Default: 2, 4, 6; 8 in `TODO.md`.*
8. **Default `sparse_from`.** Keep `Primal` (the primal mass matrix carries
   the metric) for every pair? *Default: keep `Primal`.*
9. **Orders above the geometry's accuracy** (order 6 on CG coordinates of
   degree 3 or less): allow and document, or `TypeError`? *Default: allow
   and document.*
10. **Barycentric dual vertices** at order 4 or 6 with the dual basis in
    use: `TypeError`, or allow with a documented `O(h^2)` cap? *Default:
    `TypeError`.*
11. **Assembly indices.** Global COO indices (works with stencil width 1),
    or require a topology stencil width of at least `p`, as `HighOrder`
    requires `order / 2 - 1`? *Default: global indices; only the
    matrix-free kernel of step 3 needs width `p`.*
12. **MGD `ProxyReconstruction`** (G.2): include in step 4? *Default: yes.*
13. **Test budget.** Identities in CTest everywhere on small grids, 1D/2D
    rates in CTest, 3D rate tables in a separate convergence executable?
    *Default: yes.*
