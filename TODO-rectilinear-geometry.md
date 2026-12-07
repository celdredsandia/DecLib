# Plan: rectilinear geometries, dual-uniform layouts and high-order Hodge stars

This file is a plan, not documentation. It describes what to change, how
the changes build on the code that exists now, how they are tested and
documented, and the decisions taken on it (section L). When the work is done this file is
deleted and the matching items of `TODO.md` are removed or narrowed.

Scope, as requested:

1. **Rectilinear geometry.** Different spacings `dx`, `dy`, `dz`, each
   uniform along its axis up to the cells at a boundary. It replaces
   `stag::UniformGeometry`, which becomes a special case.
2. **Choice of the uniform complex.** On each non-periodic axis, the uniform
   cells are either the primal cells (as now, with half dual cells at the
   boundary) or the dual cells (the complex that is cut by the boundary),
   with irregular primal cells at the boundary instead.
3. **Hodge star and extrusion changes** that the new geometry needs. The
   dimension-split reconstructions of the extrusion interior product stay
   as they are in the uniform interior and only need the spacing of each
   axis and the irregular cells next to a boundary.
4. **High-order mimetic Hodge stars** (`HodgeScheme::HighOrder`), following
   PAM's `hodge_star.h` and `hodge_star_layer.h`
   (E3SM-Project/PAM, `dynamics/spam/src/operators/`), generalized to 1–3
   dimensions and every degree.

Contents

- A. What exists now
- B. `RectilinearGeometry` (items 1 and 2)
- C. The dual-uniform layout in detail (item 2)
- D. Consumers of the spacing (item 3)
- E. The extrusion interior product and its relatives (item 3)
- F. The diagonal Hodge star on the new layouts (item 3)
- G. High-order Hodge stars (item 4)
- H. Python, checkpoints and `declib.post`
- I. Tests
- J. Documentation
- K. Order of work
- L. Decisions

---

## A. What exists now

- **`stag::UniformGeometry<Dim>`** (`include/declib/stag/uniform_geometry.hpp`,
  `src/stag/uniform_geometry.cpp`) already takes a length *and* a cell
  count per axis, so `h_a = L_a / N_a` can differ between axes today
  (`dx != dy != dz` works). What it cannot do is vary the spacing along an
  axis: every primal cell has width `h_a`, dual cells crossing a
  non-periodic boundary plane are half cells (`h_a / 2`), and ghost cells
  beyond the boundary are whole cells. It implements `measure`,
  `coordinates`, `de_rham`, `de_rham_boundary`, `de_rham_exterior`,
  `pair_average` (materials) and `interpolant`, all from the formula
  `x_i = origin + i h`.
- **Code that reads the spacing directly** with
  `dynamic_cast<const stag::UniformGeometry<Dim>*>`:
  - `src/stag/interior.cpp` (`uniform_spacing`, `IxGrid::h`): the boundary
    fluxes and traces of dual-hosted forms (extrapolation from targets at
    `h/2, 3h/2, 5h/2`), which throw on any other geometry;
  - `src/operators/derived.cpp` (`is_uniform`): the fourth-order face
    density of `DensityWeightedVelocity`;
  - `src/operators/proxy.cpp`, `src/operators/velocity_gradient.cpp`
    (`spacing_of`): cell-centre reconstructions and one-sided stencils at
    the boundary;
  - `src/io/checkpoint.cpp`: only `UniformGeometry` meshes can be saved;
  - `python/src/core.cpp`, `python/declib/geometry.py`: `spacing()`,
    `lengths()`;
  - `python/declib/post/hdf5.py` (`MeshData.spacing`,
    `vertex_coordinates`, `center_coordinates`).
- **Extrusion reconstructions** (centered, upwind, WENO3, WENO5) and the
  velocity interpolation of order 2, 4, 6 work in index space along each
  axis on densities (value / measure), so anisotropic spacing already works
  in the interior. The fourth-order product correction
  `<u a> = <u><a> + sum_c h_c^2/12 d_c<u> d_c<a>` uses central differences
  of neighbouring targets, in which `h_c` cancels.
- **Diagonal Hodge star** (`src/operators/hodge_star.cpp`): the sign stencil
  of `detail::hodge_stencil` scaled by `measure(range) / measure(domain)`.
  It reads only `Geometry::measure`, so it follows any new geometry
  without change. The dual-to-primal star is built on the opposite complex
  so that `star star = (-1)^{k(n-k)}` holds exactly, and `codifferential`
  uses it as `star^{-1}`.
- **`HodgeScheme::Galerkin` and `HodgeScheme::HighOrder`** are declared and
  throw. `is_diagonal()` is used by the solvers (diagonal fast path),
  `Compose::assemble`, `MultiOperator` and `SkewLieDerivative` (which
  requires a diagonal star).
- **Stencil engine** (`src/stag/stencil.*`): constant-coefficient terms per
  destination stratum plus a pointwise `num/den` scale. Enough for a
  high-order star in a periodic, uniform interior, not for the modified
  rows next to a boundary.
- **Topology halo**: `Topology::Options::stencil_width` defaults to 1;
  WENO5 already asks for 3.

## B. `RectilinearGeometry` (items 1 and 2)

### B.1 Class

`stag::RectilinearGeometry<Dim>` in `include/declib/stag/rectilinear_geometry.hpp`,
replacing `UniformGeometry` (see L.1):

```cpp
template <int Dim>
class RectilinearGeometry final : public declib::Geometry {
public:
    struct Options {
        std::array<Real, Dim> lengths{};   // L_a; zero entries mean 1
        std::array<Real, Dim> origin{};    // low corner
        // Which complex has uniform cells along each axis. Ignored on
        // periodic axes, where both are uniform.
        std::array<Complex, Dim> uniform = filled(Complex::Primal);
    };
    static std::shared_ptr<const RectilinearGeometry> create(TopologyPtr, const Options& = {});

    Real spacing(int axis) const;          // the uniform width h_a
    Real length(int axis) const;
    Real origin(int axis) const;
    Complex uniform_complex(int axis) const;
    const AxisGrid& axis(int a) const;     // 1D description, below
    // Geometry overrides: measure, coordinates, de_rham, de_rham_boundary,
    // de_rham_exterior, pair_average, interpolant, is_orthogonal() = true.
};
```

The defaults reproduce today's `UniformGeometry` exactly, so every existing
test passes unchanged after a rename.

### B.2 One description per axis

Everything metric is a tensor product of 1D grids, so the geometry stores
one small, device-copyable `stag::AxisGrid` per axis (a plain struct, no
arrays: the irregular cells are known in closed form):

```cpp
struct AxisGrid {
    int N;                 // primal cells
    bool periodic;
    Complex uniform;       // Primal or Dual (Primal when periodic)
    Real origin, length, h;
    // Positions, for every integer index including the ghost layers:
    KOKKOS_INLINE_FUNCTION Real vertex(int i) const;   // primal vertex x_i
    KOKKOS_INLINE_FUNCTION Real centre(int i) const;   // dual vertex c_i, inside primal cell i
    // Widths of the parts inside the domain (zero for cells outside):
    KOKKOS_INLINE_FUNCTION Real primal_width(int i) const;  // [x_i, x_{i+1}]
    KOKKOS_INLINE_FUNCTION Real dual_width(int i) const;    // [c_{i-1}, c_i] cut by the boundary
    // Whole widths, for ghost cells and exterior data:
    KOKKOS_INLINE_FUNCTION Real primal_width_whole(int i) const;
    KOKKOS_INLINE_FUNCTION Real dual_width_whole(int i) const;
};
```

`measure`, `coordinates`, the three de Rham maps, `pair_average` and
`interpolant` are rewritten once in terms of `AxisGrid` (the cell extent
along axis `a` is `[vertex(i), vertex(i+1)]` for a primal extent and
`[centre(i-1), centre(i)]` cut at the boundary for a dual extent), instead
of the scattered `origin + i h` formulas. Kernels that need positions
(`interior`, `proxy`, `velocity_gradient`, face density) get the
`AxisGrid`s through one helper,
`stag::detail::axis_grids(const Geometry&) -> std::optional<std::array<AxisGrid, 3>>`,
which replaces the five copies of the `dynamic_cast` ladder.

### B.3 The two layouts on a non-periodic axis

With `N` primal cells on `[0, L]` (origin dropped):

| | primal-uniform (now) | dual-uniform (new) |
|---|---|---|
| uniform width | `h = L / N` | `h = L / (N + 1)` |
| primal vertices | `x_i = i h`, `i = 0..N` | `x_0 = 0`, `x_i = (i + 1/2) h` for `i = 1..N-1`, `x_N = L` |
| dual vertices | `c_i = (i + 1/2) h` (cell centres) | `c_i = (i + 1) h` |
| interior primal cells | `h` | `h` |
| boundary primal cells | `h` | `3h/2` |
| interior dual cells | `h` | `h` |
| dual cells crossing the boundary (inner part) | `h/2` | `h` |
| dual vertex in a boundary primal cell | at its centre | at `2/3` of its width from the wall, not at its centre |

So in the dual-uniform layout the dual vertices, together with the
boundary dual vertices on the walls (`0` and `L`), form a uniform
vertex-centred grid of spacing `h`, and the primal grid is the staggered
one, with its two irregular cells against the walls. This is the only
layout in which every inner dual cell has the same width; see L.2.

On a periodic axis both layouts are the same uniform grid, so `uniform` is
ignored there (L.2).

### B.4 Ghost layers

Exterior data (`Form::set_exterior_values`) and the reconstructions read
cells beyond the walls. Their geometry is the **mirror image** of the
interior across the wall: on the primal-uniform layout that is exactly what
the code does now (whole primal cells of width `h`, whole dual cells beyond
the cut ones); on the dual-uniform layout it gives a ghost primal cell of
width `3h/2`, a dual vertex at `-h`, and a dual cell `[-h, h]` crossing the
wall, cut into two halves of width `h`. Mirroring keeps every stencil that
crosses a wall symmetric, which the high-order star's boundary treatment
and the outflow extrapolations rely on (L.3).

### B.5 `DualPlacement`

`dual_placement()` stays `Circumcentric`: dual vertices are at the centres
of all primal cells except the boundary cells of a dual-uniform axis. The
documentation says so; no new enum value.

## C. The dual-uniform layout in detail (item 2)

What changes for each object when an axis is dual-uniform:

- **Topology and storage:** nothing. The layout is pure geometry: the
  DMStag strata, the extended dual boundary cells, the boundary spaces and
  the essential/natural condition machinery are the same. Only measures and
  positions change.
- **Exterior derivative, topological pairing, trace, boundary d:**
  metric-free, unchanged.
- **Diagonal Hodge star and boundary Hodge star:** follow `measure()`
  automatically (section F).
- **de Rham maps:** integrate over the new cell extents. The boundary de
  Rham map integrates over the parts of the extended dual cells that lie in
  the wall, which are now inner dual extents of width `h` along the other
  dual-uniform axes.
- **Materials (`pair_average`):** the diamonds are built from the same
  extents; with a dual-uniform axis a boundary diamond is
  `[0, 3h/2] x ...` on the primal side and `[0, h]` on the dual side.
- **`interpolant`:** multilinear interpolation between vertex positions and
  piecewise constant on primal cells, using the `AxisGrid` positions
  instead of `floor((x - o) / h)` (a two-branch lookup: closed form inside,
  special case in the boundary cells).
- **ProxyReconstruction / VelocityGradient:** use positions; see D.

Expected effect on accuracy, to be measured (I.3): the diagonal star is
second order in the interior on both layouts. On the dual-uniform layout
the dual vertex of a boundary primal cell is off its centre, which makes
the star first order locally in one cell per wall; for the Poisson problem
and the Hodge Laplacian a first-order local error in O(1) boundary cells
usually still gives second order globally. The tests decide; if it does
not hold, the fix is a corrected star entry for those cells (L.2). In
exchange, forms hosted on the dual complex no longer have half cells at
the wall, which removes the order-3/2 limit on natural data of `delta u`
for dual-hosted forms noted in `TODO.md` ("Natural conditions on forms
hosted on the dual complex") on dual-uniform axes.

## D. Consumers of the spacing (item 3)

| File | Now | After |
|---|---|---|
| `src/stag/interior.cpp` | `IxGrid::h[3]`, throws off `UniformGeometry` | `IxGrid::axes[3]` (`AxisGrid`), see E |
| `src/operators/derived.cpp` | `is_uniform()` gate for the fourth-order face density | gate on `axis_grids()`; face weights from positions near walls |
| `src/operators/proxy.cpp` | `spacing_of()`, cell widths `h[a]` | `primal_width`/`dual_width`, positions for the one-sided boundary stencils |
| `src/operators/velocity_gradient.cpp` | `1 / h[c]` and one-sided stencils through the three nearest centres | the same stencils from positions (exact for affine fields on both layouts) |
| `src/io/checkpoint.cpp` | saves `lengths`, `origin` | also `uniform` per axis (H) |
| `python/src/core.cpp`, `python/declib/geometry.py` | `UniformGeometry`, `spacing`, `lengths` | `RectilinearGeometry(topology, lengths, origin, uniform)`, `spacing`, `lengths`, `uniform_complex` |

Every one of these keeps its current numbers on primal-uniform axes; the
tests in I.1 check that bit-for-bit where the arithmetic is unchanged.

## E. The extrusion interior product and its relatives (item 3)

The reconstructions are dimension split and already run per axis, so the
interior of the grid needs nothing new: with `dx != dy != dz` each axis
uses its own index-space stencils on densities, exactly as now. What
changes is the band of at most three faces next to each wall where a
stencil touches an irregular cell:

1. **`IxGrid`** carries the three `AxisGrid`s instead of `h[3]`.
2. **Reconstruction weights near walls.** On a dual-uniform axis the
   primal cells against the walls have width `3h/2`, so for primal-hosted
   forms the centered, upwind and WENO reconstructions at the first faces
   read densities of unequal cells. Precompute, per axis and per side, the
   reconstruction coefficients for the faces whose stencil touches the
   irregular (or mirrored ghost) cell: exact polynomial reconstruction from
   cell averages on the actual widths for the centered and upwind
   candidates, and for WENO3/WENO5 the non-uniform candidate polynomials,
   their linear weights and their smoothness indicators (the standard
   non-uniform WENO formulas). The kernels select these tables by index
   near the wall and the constant ones elsewhere, so the interior cost is
   unchanged. Dual-hosted forms on a dual-uniform axis see uniform cells
   up to the wall (their cut cells are whole cells of width `h` inside),
   so they need only the closure of item 4.
3. **Velocity interpolation** of order 4 and 6 near the walls uses weights
   from the actual positions (Lagrange weights at the stored points), in
   the same per-index tables.
4. **Boundary fluxes and traces of dual-hosted forms**
   (`boundary_walk`): the extrapolation from targets at `h/2, 3h/2, 5h/2`
   becomes extrapolation from the targets' actual distances to the wall
   (`h, 2h, 3h` on a dual-uniform axis, measured from `AxisGrid`), and the
   "needs a uniform geometry" error goes away.
5. **Fourth-order product correction:** unchanged in the interior; at the
   faces in the band the central difference uses the actual target
   spacing.
6. **Fourth-order face density** (`DensityWeightedVelocity`) and the
   adjoint fiber and Lie derivative paths built on the same kernel inherit
   items 2–5.

Linearizations, matrix-free transposes and assembly use the same tables,
so the operator capability contract (`tests/test_contract.cpp`) needs only
new grids, not new code paths.

## F. The diagonal Hodge star on the new layouts (item 3)

No code change: it is `measure(range) / measure(domain)` per pair, and
`measure()` now knows the layout. The boundary Hodge star likewise uses the
codimension-1 measures of the boundary cells. What changes is
documentation (the half-cell remarks become layout dependent) and the
convergence tests. The only possible addition is the corrected entry for
the off-centre boundary cells (C, L.2), and only if the measured rates
need it.

## G. High-order Hodge stars (item 4)

### G.1 What PAM does

In `hodge_star.h` / `hodge_star_layer.h` (2D horizontal layers, periodic,
uniform) every star is a diagonal measure ratio (`H*geom`) times a 1D,
symmetric, constant-coefficient stencil along certain axes, with orders 2
(1 point), 4 (3 points) and 6 (5 points):

| PAM | Map (2D) | Stencil before the measure ratio |
|---|---|---|
| `H0`, `H0bar` | 0-form at a point -> 2-form | diagonal only |
| `H1` | straight 1-form on edges -> twisted 1-form | along the axis of component `d`: `[-1, 26, -1]/24` (4th), `[9, -116, 2134, -116, 9]/1920` (6th) |
| `H1bar` | twisted 1-form -> straight 1-form | diagonal only (`-v`) |
| `H2` | straight 2-form on cells -> twisted 0-form | centre + sum over axes of `[-1, 2, -1]/24` (4th), `[9, -116, 214, -116, 9]/1920` (6th) |
| `H2bar` | twisted 2-form on dual cells -> straight 0-form | the same as `H2` |
| `H1hat`, `H2barhat` | Fourier symbols of `H1`, `H2bar` | for spectral inversion on periodic grids |

These stencils are the 1D **deconvolution** from a cell average to the
point value at the cell centre:
`u(c) = ubar - (1/24) delta^2 ubar + (3/640) delta^4 ubar + O(h^6)`
(`3/640 = 9/1920`). So PAM's rule is: deconvolve along every axis the
source cell spans, then multiply by the diagonal measure ratio. Sources at
points (0-cells) need nothing, which is why `H0`/`H0bar` are diagonal. The
one exception is `H1bar`, which PAM leaves diagonal although its source
spans an axis. I read component `d` of a straight 1-form as the edge along
axis `d` (the shift in `compute_H1` is along `d`), which makes `H1` this
rule too (L.4).

The stencils are symmetric with positive symbols (`(26 - 2 cos t)/24 >= 1`,
and `>= 1` for the 6th-order one), so each star is symmetric positive
definite: it defines an inner product, which is what makes it mimetic
(energy identities survive).

### G.2 Generalization to 1–3 dimensions and every degree

For a pair of a primal `ks`-cell `sigma` spanning axes `A` and its dual cell
spanning the complement `A^c`:

- **Source axes:** the star from the primal side deconvolves along `A`,
  the star from the dual side along `A^c`.
- **Target axes** (only in the "full" variant, L.4): convolve along the
  axes of the target cell, point value -> cell average, with
  `ubar = u + (1/24) delta^2 u - (17/5760) delta^4 u + O(h^6)`
  (`[1, 22, 1]/24`, `[-17, 308, 5178, 308, -17]/5760`). The PAM variant
  stops after the deconvolution, so its result is the point value at the
  dual cell's centre times the dual measure: exact for target 0-cells,
  second order as an integral over a larger target cell. Problems posed in
  the mimetic way (sources given as integrals on the target complex, as
  SPAM does) still converge at the stencil's order.
- **Several axes:** combine the 1D operators as a **tensor product**,
  applied axis by axis. PAM's `H2` adds the 1D corrections instead; the two
  agree to fourth order, but the sum drops the cross term
  `delta_x^2 delta_y^2 / 576` and so is only fourth order at "6th order"
  for cells spanning two or more axes (L.4).
- **Direction and inverse:** each primal-dual pair gets one stencil star,
  and the opposite direction is its exact inverse (a solve), so that
  `star star = (-1)^{k(n-k)}`, `codifferential` is the exact adjoint of
  `d` and every identity that holds for the diagonal star still holds
  (Chris, L.4: keep the codifferential exact). **The user chooses, for each
  primal-dual pair (each primal cell dimension `ks`), which direction is
  the sparse stencil star and which is the dense one (the inverse
  solve).** The default puts the stencil on the direction whose source
  cells span more axes (ties, the middle degree in even dimension, on the
  primal-to-dual direction), which reproduces PAM's `H1`, `H2` and
  `H2bar`; `H0` then becomes the inverse of `H2bar` instead of a diagonal.
  Independent stencils in both directions (PAM's own practice) are not
  offered.
- **Bundles:** the same stencil per fiber component.
- **Anisotropy:** the 1D coefficients are dimensionless, so different
  `h_a` per axis change only the measure ratio.

### G.3 Boundaries

Near a non-periodic wall the stencil reaches irregular cells (half dual
cells on a primal-uniform axis, `3h/2` primal cells on a dual-uniform
axis) and cells outside the domain. Chosen treatment (L.3):
**symmetric truncation**. Rows and columns of cells whose stencil would
reach an irregular or outside cell keep only the diagonal (second-order)
entry, and the couplings to them are removed from their neighbours'
rows. A symmetric, strictly diagonally dominant matrix stays so after a
symmetric truncation, so the star stays symmetric positive definite and
mimetic, at the price of second-order accuracy in a band of one or two
cells per wall. One-sided high-order closures keep the order but break the
symmetry; summation-by-parts closures could keep both and are a TODO item.

### G.4 Implementation

- `HodgeScheme` stays an enum; a small options struct carries the order
  and variant, convertible from the enum so that every existing
  `HodgeScheme` argument keeps working (L.5):

  ```cpp
  struct HodgeOptions {
      HodgeScheme scheme = HodgeScheme::Diagonal;
      int order = 4;                                    // 2, 4, 6 for HighOrder
      HighOrderVariant variant = HighOrderVariant::Pam; // or Full
      // Per primal cell dimension ks = 0..3: the complex whose cells are
      // the source of the sparse stencil star of that primal-dual pair
      // (Primal: primal -> dual is the stencil, dual -> primal its inverse
      // solve; Dual: the reverse). nullopt: the default rule of G.2.
      std::array<std::optional<Complex>, 4> sparse_from{};
      HodgeOptions(HodgeScheme s = HodgeScheme::Diagonal);
  };
  ```

  The choice is per pair, so one `HodgeOptions` passed to
  `codifferential` or `hodge_laplacian` fixes every star they build
  consistently, and the Hodge star of a pair and the star of the opposite
  direction always agree on which one is the solve.

  `HodgeStar::create`, `codifferential`, `hodge_laplacian`, `mass` and
  the Python mirrors take `HodgeOptions`. Order 2 is the diagonal star.
- **Kernel** `src/stag/hodge_high_order.{hpp,cpp}`: per axis and per role
  (deconvolve / convolve / identity) a table of 1D weights, constant in
  the interior with per-index overrides in the boundary band (G.3). Apply
  = scale by `1/measure(domain)`, then one 1D sweep per axis in `A` or
  `A^c` with a temporary ghosted vector between sweeps
  (`DMLocalToLocal` / halo exchange), then scale by `measure(range)`. A
  6th-order star needs `stencil_width >= 2`; `create` throws `TypeError`
  with the fix if the topology's halo is narrower.
- **Transpose:** the matrix is symmetric up to the diagonal measure
  scalings, so `apply_transpose` is the same sweeps in reverse order with
  the scalings swapped: matrix-free, as the capability contract asks.
- **Assembly:** COO from the tensor product of the 1D tables (exact
  sparsity: up to `5^|axes|` entries per row).
- **Dense direction:** a `LinearOperator` that applies the inverse with
  `KSPCG` + Jacobi on the assembled stencil star (condition number below
  1.2 per axis for the 4th-order stencils, below 1.6 in 3D, so a handful
  of iterations), with the
  tolerance from `KSPOptions`; `assemble()` of the inverse throws
  `TypeError` (dense), like `inverse()` of other non-diagonal operators.
  `is_diagonal()` is false in both directions.
- **Not supported at first, with clear `TypeError`s and `TODO.md` items:**
  materials with `HighOrder` (diamond weights do not commute with the
  stencil; a symmetric `W^{1/2} S W^{1/2}` form is the likely answer),
  `BoundaryHodgeStar` with `HighOrder`, and `SkewLieDerivative` (needs a
  diagonal star already). `HodgeScheme::Galerkin` stays as it is.

## H. Python, checkpoints and `declib.post`

- Python: `dl.RectilinearGeometry(topology, lengths=..., origin=...,
  uniform=("primal", "dual", ...))` and `HodgeStar(space,
  scheme="high_order", order=4, variant="pam")`, with NumPy docstrings
  cross-referencing the C++ entities.
- Checkpoints: add a `uniform` attribute per axis to the mesh group and
  bump `declib_format_version`; files without it load as primal-uniform
  (every existing file), in C++ and in `declib.post`.
- `declib.post`: `MeshData` gains `uniform`, and `spacing`,
  `vertex_coordinates`, `center_coordinates`, `measures` and the plot
  geometry use the layout (the plots of dual cells and half cells in
  `declib.post.plot` take their extents from these).

## I. Tests

Every test loops over dimensions 1–3, both grid mappings, both
orientations and periodic and bounded axes where it makes sense, with at
least 4 cells per axis, on 1, 2 and 4 ranks. Grids are anisotropic by
default (for example `L = (1, 0.7, 0.45)`, `N = (8, 6, 5)` scaled), and
bounded cases cover primal-uniform, dual-uniform and mixed axes.

1. **Geometry** (`tests/test_geometry.cpp`, new): primal and dual measures
   each sum to the domain volume; boundary measures sum to the boundary
   area; coordinates match the table in B.3; de Rham of polynomials is
   exact to the quadrature order on every cell family including boundary
   and exterior cells; the default options give bit-identical measures to
   the old `UniformGeometry` (golden values).
2. **Identities on the new layouts:** `d d = 0`, Stokes and the boundary
   pairing identity (metric-free, as a smoke test of the plumbing),
   `star star = ±1`, `<a, star a> >= 0`, adjointness of `codifferential`,
   apply/assemble/shell agreement.
3. **Convergence** (`test_convergence.cpp`, `test_natural_conditions.cpp`):
   Hodge Laplacian and Poisson, primal and dual hosted, essential and
   natural conditions, rate 2 on anisotropic grids for both layouts; the
   order of natural data of `delta u` on dual-hosted forms on dual-uniform
   axes measured and recorded.
4. **Extrusion** (`interior_convergence` gains `--uniform primal|dual|mixed`
   and anisotropic lengths; `test_interior.cpp`, `test_inflow.cpp`,
   `test_advection.cpp`): rates of every reconstruction and velocity order
   on both layouts, matching the periodic rates in the interior;
   conservation and energy identities unchanged.
5. **High-order stars** (`test_hodge_star.cpp`): symmetry and positive
   definiteness (matrix and `x^T S x`), `star star = ±1` through the
   inverse for both choices of `sparse_from` on every pair (and
   `codifferential` the exact adjoint of `d` with either), matrix-free
   transpose against the assembled transpose, PAM's
   2D `H1`, `H2`, `H2bar` reproduced entry for entry by the `Pam` variant
   with additive combination (as a check of the stencils, L.4), and
   convergence: star of the de Rham map against the de Rham map of the
   continuum star at orders 4 and 6 on periodic grids for every degree;
   Hodge Laplacian / Poisson at orders 4 and 6 on periodic grids; on
   bounded grids the measured rates (expected 2 in L-infinity with
   truncation, higher in L2), recorded in the docs.
6. **Contract:** `HodgeStar` with `HighOrder` and its inverse in
   `tests/test_contract.cpp`.
7. **Python:** the mirrors of the new options, and a checkpoint round trip
   with a dual-uniform axis, including loading a version-1 file.

## J. Documentation

- `structured-grids.rst`: the "Geometries" section rewritten for
  `RectilinearGeometry`: the per-axis spacing, the two layouts with the
  table of B.3, the ghost-layer mirror rule, and diagrams of both layouts
  in 1D and 2D (primal and dual grids overlaid, boundary cells
  highlighted), drawn in `docs/user-guide/figures/make_figures.py`.
- `linear-operators.rst`: a "High-order Hodge stars" section: the rule of
  G.2, the stencil and symbol tables, the variants, the boundary
  treatment, the inverse, the measured rates, and C++ and Python examples.
- `boundary-conditions.rst`, `products.rst`: the half-cell remarks made
  layout dependent; the extrusion near walls on dual-uniform axes.
- `checkpointing.rst`, `post-processing.rst`: the `uniform` attribute and
  the format version.
- README status list, `docs/developer/testing.rst`, `architecture.rst`
  (the `AxisGrid` helper), examples renamed to `RectilinearGeometry`.

## K. Order of work

Each step is its own pull request on a new branch, with its tests and docs.

1. **(Done.) `RectilinearGeometry` replaces `UniformGeometry`**, primal-uniform
   only: `AxisGrid`, the rewritten geometry methods, `axis_grids()` in
   every consumer, Python, checkpoint attribute and format version,
   `declib.post`. Anisotropic grids added to the existing tests. No
   change in numbers.
2. **(Done.) Dual-uniform layout:** `AxisGrid` positions and widths, ghost mirror,
   all geometry methods; identity and convergence tests on both layouts
   (I.1–I.3); docs and diagrams of the layouts. The consumers of step 3
   throw `TypeError` on dual-uniform bounded axes until then. Measured: the
   Poisson problem stays second order on both layouts (approached from
   below for primal-hosted unknowns, 1.70 -> 1.86 in 2D mixed), so no
   corrected star entry was added.
3. **(Done.) Extrusion and its relatives on irregular boundary cells:**
   position-based weights within a few faces of a dual-uniform wall
   (computed in the kernels from `AxisGrid`, not tabulated: the uniform
   weights stay literal elsewhere, so uniform primal cells are unchanged),
   proxy, velocity gradient, face density, the NumPy proxy;
   `interior_convergence` takes a grid (periodic, primal, dual) and
   anisotropic lengths; the tests run on both layouts. Measured: centered,
   WENO3 and WENO5 keep their rates for primal-hosted forms; upwind's Lie
   derivative of primal-hosted k-forms (k >= 1) has a bounded error next to
   the walls (zeroth order, like the half cells of dual-hosted forms with
   uniform primal cells); dual-hosted k-forms stay first order next to the
   walls, and dual-hosted 0-forms drop from third to second order for WENO5
   (the trace splits the cut cells of d alpha). Recorded in `TODO.md`.
4. **(Done.) High-order Hodge stars, periodic:** `HodgeOptions`, the 1D tables,
   the sweep kernel, transpose, assembly, the inverse direction, Python;
   I.5 (periodic), I.6. Deviations from G.4: the stencil is one fused
   tensor-product `StencilOp` kernel (rows of up to 125 terms) rather than
   one sweep per axis, and it assembles through the same terms; the
   transpose of the sparse star uses its assembled matrix (the default of
   `LinearOperator`; a matrix-free kernel is a `TODO.md` item); the inverse
   is a matrix-free GMRES solve preconditioned by the diagonal star
   (Jacobi, via the new `LinearSolverOptions::pc_type`), which never
   assembles the stencil. Measured on periodic grids: `Full` converges at
   orders 4 and 6 for every degree in both directions; `Pam` at the order
   for 0- and n-forms and at order 2 for the degrees in between; the Hodge
   Laplacian with `Full` stars at the order of the stars.
5. **High-order Hodge stars on bounded grids:** the symmetric truncation
   on both layouts, measured rates, docs; delete this file and update
   `TODO.md`.

## L. Decisions

Chris answered the open questions in review on 2026-12-06:

1. **`UniformGeometry` is removed** (C++ and Python) in step 1.
   `RectilinearGeometry`'s default options reproduce the existing geometry
   exactly, and old checkpoints still load.
2. **Dual-uniform layout as proposed:** `h = L / (N + 1)`, irregular
   primal cells of `3h/2` at the walls, the dual vertex of each boundary
   cell at `h` from the wall. The per-axis option `uniform` is *ignored* on
   periodic axes (not rejected). A corrected star entry for the off-centre
   boundary cells is added only if the measured rates need it.
3. **Symmetric truncation** at walls for the high-order star;
   summation-by-parts closures go to `TODO.md`.
4. **Exact codifferential:** one stencil star per primal-dual pair with the
   opposite direction its exact inverse, and the user chooses, per pair,
   which direction is sparse and which is the dense inverse solve
   (`HodgeOptions::sparse_from`, G.4). No independent two-way stencils.
   The other points of this question drew no objection and stay as
   proposed: variant `Pam` by default plus `Full`; tensor-product
   combination across axes; component `d` of a straight 1-form on the
   edges along axis `d` (PAM's `H1` deconvolves along the edge).
5. **`HodgeOptions`** implicitly constructible from `HodgeScheme`, as
   proposed.
6. **Stretched spacing** is out of scope here; it will be part of a
   general curvilinear grid task later (`TODO.md`).
