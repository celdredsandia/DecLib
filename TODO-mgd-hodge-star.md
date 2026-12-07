# Plan: high-order Galerkin Hodge stars from the mimetic Galerkin difference basis

This file is a plan, not documentation. It describes what to change, how
the changes build on the code that will exist when the work starts, how
they are tested and documented, and the questions for Chris (section J,
each with a suggested default). When the work is done this file is
deleted and the matching items of `TODO.md` are removed or narrowed.

Scope, as requested: a Galerkin Hodge star that uses the **mimetic
Galerkin difference (MGD) basis** in place of the lowest-order Whitney
basis. At the lowest order the two bases are the same, so the existing
`HodgeScheme::Galerkin` star is the order-2 member of the family; orders
4 and 6 are new. The star keeps everything the Galerkin star has now:
both directions of each primal-dual pair with the user choosing the sparse
side (`HodgeOptions::sparse_from`), the Krylov inverse, rectilinear and
mapped geometries, scalar and tensor materials.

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
- D. The two sides of a pair: de Rham side and moment side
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
- At `p = 1` every function is the existing Whitney function, so the
  order-2 star is the current Galerkin star (to round-off; the wall rule
  of E.4 is the only place where a choice could make them differ).
- The mass matrix of any basis is a Gram matrix, so it is **symmetric
  positive definite whatever the wall treatment**: high order at walls
  needs no closure design (contrast with the SBP work on `HighOrder`).

## C. What a 1D study measured

Scripts in the project files (`mgd-study/`: `mgd1d.py`, `dual1d.py`,
`dual_primalsparse.py`, `layouts1d.py`); none of this is library code.
Order = `p + 1`.

| Check | p = 1 (order 2) | p = 3 (order 4) | p = 5 (order 6) |
|---|---|---|---|
| Matches Whitney | `M0 = h[1,4,1]/6`, `M1 = I/h` exactly | | |
| Half-bandwidth `M0` / `M1` | 1 / 0 | 3 / 2 | 5 / 4 |
| Condition number `M0`, periodic / bounded (`N`-independent) | 3.0 / 4.0 | 2.6 / 6.7 | 2.5 / 15.6 |
| `M R u` against the moments `int W_i u` (periodic) | 2 | 4 | 6 |
| `M0 R0 u` against `|dual cell| u(x_i)` (point value) | 2 | 4 | 6 |
| `M0 R0 u` against dual-cell integrals | 2 | 2 | 2 |
| `M1 R1 u` against `u` at dual vertices | 2 | 2 | 2 |
| Pairing `R(w)^T M R(u)` against `int u w` | 2 | 4 | 6 |
| Poisson, primal 0-forms, periodic (nodal max error) | 2 | 6 | ~10 (round-off at N = 64) |
| Poisson, primal 0-forms, Dirichlet / Neumann | 2 / 2 | 4 / 4 | 6 / 6 |
| Same, `UniformDual` layout, Dirichlet | 2 | 4 | 6 |
| Same, smooth map, basis in reference coordinates | 2 | 4 | 6 |
| Dual-hosted Poisson, `sparse_from Primal`, data and error in moments | 2 | 6+ | 7 |
| Same, data as point values at dual vertices | 2 | 2 | 2 |
| Dual-hosted Poisson, `sparse_from Dual`, wall functions merged (now) | 2 | 2 | 2 |
| Same, wall functions read natural boundary data | 2 | 4 | 6 |

Three findings shape the plan:

1. The star is high order **as a Galerkin (weak) star**: the dual-side
   values it produces are moments against the basis, accurate to order
   `p + 1` as moments, but only second order as dual-cell integrals
   (section D).
2. With moment data, high order holds **up to the walls** on every layout
   and on mapped grids, for both primal- and dual-hosted problems, when the
   sparse direction is primal-sourced.
3. A **dual-sourced** direction needs the basis functions of the extended
   boundary cells next to walls with their natural boundary data; merging
   them into the inner functions, as the Whitney star does now, caps it
   at order 2 (E.4, J.3).

## D. The two sides of a pair: de Rham side and moment side

For each primal-dual pair, the sparse direction is
`(star a)_i = s_i (W_i, w Pi a)`, with `W` the basis of its source complex
and `Pi a` the MGD reconstruction of the cochain `a`.

- **De Rham side** (the source of the sparse direction): cochains are
  integrals over cells, as now; the de Rham map, `d`, the interior
  product, proxies and plots read them as such.
- **Moment side** (the range of the sparse direction): the star produces
  `m_i = s_i int W_i ^ beta` for `beta = star_w alpha`, the pairing of the
  continuum form with a basis function. At `p = 1` the Whitney function
  is a smeared indicator of the dual cell, so moments and dual-cell
  integrals differ by `O(h^2)` and nobody had to care. At `p >= 3` they
  still differ by `O(h^2)`, and by more next to walls, where the
  stencils are one-sided (first order in the study). So data on the
  moment side must be moments.

What this needs:

- **A moment map**, the de Rham map of the moment side:
  `galerkin_moments(space, options, components)` fills a form of the
  moment-side space with `s_i int W_i ^ beta` for a continuum
  `beta` (the same `FormFunction` callbacks as `FormSpace::de_rham`,
  quadrature on the pieces of the source cells). Used for right-hand
  sides and initial data of moment-side unknowns, and by the tests. Name
  and placement: J.4.
- **Documentation** of which operators read their argument as integrals:
  the interior product, Lie derivative, `ProxyReconstruction`, natural
  boundary data and the boundary star. Applied to moment-side forms they
  are consistent to `O(h^2)` only. The guidance is to keep advected and
  plotted quantities on the de Rham side, choosing `sparse_from` per pair
  accordingly, or to map a moment-side form to the other complex with the
  star (which gives the de Rham-side form of the same field) before
  reading it.
- For `k = 0` sources the moments agree with `|dual cell| * point value`
  to order `p + 1` (the moments of `phi_j` of degrees 1 to `p`
  vanish), which is the target of PAM's `Pam` variant. For `k >= 1` they
  do not (the edge functions have a nonzero second moment), so no variant
  of the MGD star equals a `HighOrder` star. A non-symmetric "strong" form
  (dual-cell integrals of the star of the reconstruction) would give
  dual-cell integrals to high order. It is left out, since Chris requires
  symmetric stars (J.5).

## E. The star

### E.1 Options and API

Suggested (J.2): the MGD star is `HodgeScheme::Galerkin` with an order.

```cpp
struct HodgeOptions {
    HodgeScheme scheme = HodgeScheme::Diagonal;
    int order = 0;  // 0: the scheme's default (HighOrder 4, Galerkin 2)
    ...
    static HodgeOptions galerkin(int quadrature_points = 0, int order = 2);
    static HodgeOptions mgd(int order = 4, int quadrature_points = 0); // = galerkin(q, order)
};
```

- `order` 2, 4, 6 for `Galerkin` (`p = 1, 3, 5`); other values throw
  `TypeError` (J.6 on order 8). The default of `order` becomes 0, meaning
  "the scheme's default", so `HodgeOptions(HodgeScheme::Galerkin)` keeps
  building the Whitney star and `HighOrder` keeps order 4.
- `sparse_from`: unchanged, `Primal` for every pair by default for the
  Galerkin scheme (J.7).
- Python mirrors: `HodgeOptions.galerkin(quadrature_points=0, order=2)`,
  `HodgeOptions.mgd(order=4, quadrature_points=0)`.

### E.2 Both directions

- Sparse direction: `D M` with `M` the MGD mass matrix of the source
  complex (primal basis on primal nodes, dual basis on the dual nodes,
  which are reference cell centres plus the wall rule of E.4).
- Inverse direction: `M^-1 D` of the reciprocal material, CG with Jacobi
  as now. The study's condition numbers do not grow with `N` (2.5 to 16
  in 1D, the product of the per-axis numbers in `n` dimensions), so the
  iteration counts stay bounded. A tensor-product preconditioner (1D
  banded factorizations per axis, exact on rectilinear grids without a
  material) is in F.4.
- `star star = (-1)^{k(n-k)}`, the codifferential as exact adjoint of `d`,
  and `<a, star a> >= 0` hold exactly, as now.

### E.3 Degrees, layouts, minimum sizes

- Every degree `k = 0..n`, in 1 to 3 dimensions, both grid mappings, both
  orientations, bundle-valued forms (componentwise), the 2D
  1-form/`(n-1)`-form readings (`FieldKind`) as for Whitney.
- Rectilinear grids: the nodes are the actual vertex positions of the
  axis, so every `AxisLayout` works (Lagrange interpolation on the
  non-uniform nodes next to walls; the study measured full order on
  `UniformDual`). Periodic axes are uniform.
- An axis needs at least `p + 1` cells, so the stencil has distinct
  nodes. Fewer throws `TypeError` when the star is built.
- At `k = n` the MGD mass matrix is not diagonal for `p >= 3`
  (`e (x) e (x) e`, half-bandwidth `p - 1` per axis), unlike Whitney.

### E.4 Walls

- **Primal-sourced direction:** the wall vertices are dofs (with essential
  conditions as constrained dofs, unchanged), stencils shift inward, no
  extended cells are involved. Full order in the study (Dirichlet and
  Neumann).
- **Dual-sourced direction:** the dual node set along a bounded axis is
  the wall vertex, the reference centres, and the other wall vertex, with
  half cells at the walls. The functions of the extended boundary cells
  (on the walls) are not dofs. Two rules (J.3):
  - **Merge** (what Whitney does now): fold them into the inner functions
    by extrapolation. The star stays linear but is second order next to
    the wall at every `p` (study: 2, 2, 2, for every extrapolation degree
    tried).
  - **Read natural data** (suggested): keep them as columns that read the
    extended boundary cells' values, like `d` does. The star is affine,
    the matrix holds its linear part, and `boundary_lift` gives the rest;
    full order (study: 2, 4, 6; also a smaller error at `p = 1`, 1.5e-5
    against 3.3e-5). The inverse direction cannot know the natural data
    of its result, so it assumes homogeneous data; problems with
    inhomogeneous wall data on that side are posed in weak form (the
    sparse star applied to the right-hand side, as the mixed route of the
    curvilinear plan already recommends). One rule for all orders would
    change the existing order-2 star next to walls (the `TODO.md` item on
    first-order max-norm accuracy at cut cells names this option).

### E.5 Mapped geometries

- The basis lives on the reference grid, as Whitney does, so every mapped
  geometry works, orthogonal or not.
- Accuracy is capped by the geometry: CG coordinates of degree `r`
  represent the domain to `O(h^{r+1})`, so order 6 needs an analytic map
  and degree 3 coordinates give at most order 4. Suggested (J.8): allow
  every order on every map and document the cap with measured rates.
- Barycentric dual vertices: the dual-sourced direction integrates over
  the images of the reference dual boxes, an `O(h^2)` mismatch that
  defeats orders 4 and 6. Suggested (J.9): `TypeError` for a dual-sourced
  direction at order 4 or 6 with `DualPlacement::Barycentric`. The
  primal-sourced direction is unaffected.

### E.6 Materials and quadrature

- Scalar, diagonal and full tensor materials inside the integral, exactly
  as for Whitney; piecewise-constant materials per primal n-cell keep
  their pieces (the primal basis is polynomial per primal cell, the dual
  basis per dual cell split at primal planes). Smooth materials keep the
  order. A material discontinuous across cell faces limits the order, as
  it does for any Galerkin method.
- Default Gauss points per axis per piece: `p + 1` on rectilinear
  geometries (exact without a material), `p + 1 + r` for CG coordinates
  of degree `r`, `p + 4` for an analytic map. At `p = 1` these are the
  current defaults (2, `r + 2`, 5).

## F. Implementation

### F.1 Per-axis basis tables

A new internal header `src/stag/mgd_basis.hpp`: for one axis, a source
complex (primal or dual), the axis grid (or the reference grid of a mapped
geometry) and `p`, an `AxisBasis` that returns, for a source cell and a
point in it, the global node indices and values of the nonzero `phi`
(`p + 1` of them) and `e` (`p` of them), with periodic wrapping, inward
stencils at walls and the wall rule of E.4 for dual sources. Plain data,
copyable to the device. At `p = 1` it returns exactly the Whitney
coefficients of `galerkin.cpp`.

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
  Whitney star (width 1), although its rows reach `p` cells away (J.10).
- The dual wall rule: either the existing clamp generalized to
  extrapolation weights (merge), or a second COO matrix for the
  boundary columns that `apply` adds from the ghost values (natural data).

### F.3 Cost

Nonzeros per row, 3D, rectilinear (components decoupled):

| Degree | order 2 | order 4 | order 6 |
|---|---|---|---|
| `k = 0` | 27 | 343 | 1331 |
| `k = 1` (per component) | 9 | 245 | 1089 |
| `k = 2` (per component) | 3 | 175 | 891 |
| `k = 3` | 1 | 125 | 729 |

On mapped grids the components of 1- and 2-forms couple (about 3x more).
The naive cell loop costs `O((p+1)^{3n})` per cell. That is fine at order
4, but at order 6 in 3D it is minutes on the host for `32^3` cells, and
the matrix is several hundred MB.

### F.4 Fast paths (later step)

- **Rectilinear without a material** (or with a material constant per
  axis): `M` is the Kronecker product of 1D mass matrices, assembled
  directly, and its inverse is a tensor-product banded solve (exact, no
  Krylov). The same 1D factors are the preconditioner of the CG inverse
  on mapped grids.
- **Sum factorization** of the cell integrals (per-axis contractions,
  `O((p+1)^{n+1})` per cell), as a Kokkos kernel.
- **Matrix-free application** by the same kernel, with its transpose
  (the star is `D M` with `M` symmetric, so the transpose kernel is the
  forward one with the signs moved), as `AGENTS.md` asks for operators
  whose action is matrix free. Needs ghost width `p`, so it is chosen
  only when the topology's stencil width allows it, and assembly stays
  available.

## G. Everything else

1. **Boundary star:** the curvilinear plan's Galerkin `BoundaryHodgeStar`
   (Whitney forms on boundary faces) gets the MGD basis on the boundary
   grid with the same `AxisBasis` tables, so natural data can be converted
   at high order.
2. **Proxy reconstruction:** optional `ProxyReconstruction` with the MGD
   basis (`ProxyOptions::basis`), giving point values of de Rham-side forms
   to order `p + 1` for output and `declib.post`. Suggested in J.11.
3. **Solvers:** nothing new. The weak/mixed route of the curvilinear plan
   keeps every block sparse; with MGD the right-hand sides of moment-side
   unknowns come from the moment map (D). `codifferential` and
   `hodge_laplacian` keep using the dense inverse matrix free.
4. **Interior product, Lie derivative, `SkewLieDerivative`:** unchanged.
   The skew form keeps requiring a diagonal star. Their use on moment-side
   forms is documented (D).
5. **Checkpointing:** nothing to store (options are not saved). Forms keep
   their cochain values; a moment-side form saved and reloaded stays a
   moment-side form.
6. **`HighOrder` and MGD side by side:** both stay. `HighOrder` is a
   narrow stencil on rectilinear grids, of the point-value (`Pam`) or
   cell-integral (`Full`) kind, and needs the shifted layouts for better
   wall order. MGD is wider and weak, but high order everywhere including
   walls and mapped grids, with materials. A comparison table goes in the
   docs.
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
2. **Order 2 regression:** the order-2 matrices equal the current
   Galerkin star matrices to round-off on every geometry kind (except
   next to walls if J.3 switches the rule, where the new expected values
   are checked instead).
3. **Identities**, orders 4 and 6, both `sparse_from` choices: `D M`
   symmetric up to row signs, positive definite, `star star = +-1`,
   codifferential adjointness, apply / assemble / transpose agreement,
   capability contract (`tests/test_contract.cpp`).
4. **Kronecker fast path** equals the general assembly (when F.4 lands).
5. **Convergence:** star of the de Rham map against the moment map of the
   continuum star (order `p + 1`); pairing consistency; Hodge Laplacian and
   Poisson, primal- and dual-hosted, essential and natural conditions, on
   periodic and bounded grids (all four layouts), the curvilinear maps of
   `tests/mapped_common.hpp` (analytic for order 6, CG 3 for order 4).
   Rates recorded in the docs.
6. **Materials:** a constant tensor reproduces a linear change of
   variables; a smooth material keeps the order.
7. **Python:** mirrors, the moment map, one convergence check.
8. **Runtime:** the C++ suite already takes about 18 minutes, and
   order-6 matrices in 3D are large, so the identity tests run on small
   grids and the 3D convergence tables move to a convergence executable
   (like `declib_interior_convergence`), with 1D and 2D rates in CTest
   (J.12).

## I. Documentation and order of work

Documentation as `AGENTS.md` asks, in each step's pull request:
`linear-operators.rst` (the Galerkin section becomes "Galerkin Hodge
stars: Whitney and MGD bases": the basis, de Rham and moment sides, walls,
orders, measured rates, the `HighOrder` comparison table), a figure of the
1D `phi` and `e` functions for `p = 1, 3, 5` in `make_figures.py`,
`pairings.rst` (the inner product from the star is the FEEC `L^2` inner
product), `boundary-conditions.rst` (dual-sourced walls, weak form for wall
data), `solvers.rst` (moment right-hand sides), README status list,
`testing.rst`, `architecture.rst`.

Each step is its own pull request on a new branch, started on Chris's go:

1. **Basis and star.** `AxisBasis` (F.1), `HodgeOptions` order plumbing
   (E.1), generalized `galerkin_star` with global column indices (F.2),
   both directions, every geometry and material, dual walls by the J.3
   rule; H.1 to H.3, H.6, Python, docs of the definition.
2. **Moment map and convergence.** `galerkin_moments` (D), H.5 and H.7,
   documented rates, the operators-that-read-integrals guidance.
3. **Performance.** Kronecker fast path and tensor-product inverse /
   preconditioner on rectilinear grids, sum-factorized Kokkos kernel,
   matrix-free application where the stencil width allows (F.4); H.4; a
   benchmark entry in `performance-portability.rst`.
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
3. **Dual-sourced walls.** Read natural boundary data (affine star, full
   order, inverse direction assumes homogeneous data) or merge (linear,
   order 2 at walls)? And should the order-2 (Whitney) star switch to the
   same rule? *Default: read natural data at every order, including 2,
   so there is one rule.*
4. **Moment map.** A free function `galerkin_moments(space, options,
   components)`, a member of `HodgeStar` (on the sparse direction only),
   or a `Quadrature`/`FormSpace::de_rham` option? *Default: the free
   function, mirrored in Python.*
5. **Strong (non-symmetric) variant** producing dual-cell integrals: leave
   it out? *Default: leave it out (symmetry required).*
6. **Orders.** 2, 4, 6 only, or also 8 (`p = 7`, 3375 nonzeros per 0-form
   row in 3D)? *Default: 2, 4, 6; 8 in `TODO.md`.*
7. **Default `sparse_from`.** Keep `Primal` for every pair? The study
   found dual-hosted problems high order with it, given moment data.
   *Default: keep `Primal`.*
8. **Orders above the geometry's accuracy** (order 6 on CG coordinates of
   degree 3 or less): allow and document, or `TypeError`? *Default: allow
   and document.*
9. **Barycentric dual vertices** with a dual-sourced direction at order 4
   or 6: `TypeError`, or allow with a documented `O(h^2)` cap? *Default:
   `TypeError`.*
10. **Assembly indices.** Global COO indices (works with stencil width 1),
    or require a topology stencil width of at least `p`, as `HighOrder`
    requires `order / 2 - 1`? *Default: global indices; only the
    matrix-free kernel of step 3 needs width `p`.*
11. **MGD `ProxyReconstruction`** (G.2): include in step 4? *Default: yes.*
12. **Test budget.** Identities in CTest everywhere on small grids, 1D/2D
    rates in CTest, 3D rate tables in a separate convergence executable?
    *Default: yes.*
