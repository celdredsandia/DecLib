# Plan: curvilinear geometries, low-order non-diagonal Hodge stars and block-stencil extrusions

This file is a plan, not documentation. It describes what to change, how
the changes build on the code that exists now (including the
`HodgeOptions::sparse_from` mechanism of the high-order stars, which it
reuses), how they are tested and documented, and which questions are
decided (section N, Chris's answers in review on 2026-12-07). When the work is done this
file is deleted and the matching items of `TODO.md` are removed or
narrowed.

Scope, as requested:

1. **Curvilinear mesh geometry**, described by one of
   (a) an analytic map of the reference grid,
   (b) vertex coordinates with straight edges (and bilinear or planar faces),
   (c) a continuous (CG) Lagrange coordinate field of degree 1, 2 or 3.
   (a) and (c) have curved edges and faces, so the de Rham map and the
   reconstructions used for output integrate with tangents and normals that
   change from one quadrature point to the next.
2. **Hodge stars for curvilinear geometry**, three nearest-neighbour
   low-order schemes (the request listed a fourth, the barycentric star on
   the barycentric dual; it was dropped in review because it is not
   symmetric in general, N.1):
   1. Galerkin star from Whitney forms,
   2. discrete geometric star of Codecasa, Specogna and Trevisan (M2AN 50(3),
      2016, doi:10.1051/m2an/2015077),
   3. geometry-based (metric-averaged) star of Toy and Nair (MWR 145(3),
      2017, doi:10.1175/MWR-D-16-0250.1).

   Every scheme gets a material version. None is diagonal, so the user
   chooses for each primal–dual pair which direction is the sparse star and
   which is its exact inverse (a solve), exactly as for the high-order stars
   on rectilinear grids. High-order stars on curvilinear grids are a later
   project (`TODO.md`).
3. **Extrusion reconstructions on curvilinear grids:** centered, upwind,
   WENO3 and WENO5, with block (or star) stencils where the dimension-split
   pencil stencils of the rectilinear grids are not enough.
4. **Everything else** the rest of the library needs to work on such grids
   (section J).
5. **Downstream codes:** convergence tests and examples on curvilinear
   meshes in HodgeLaplacianDEC, AdvectionModelDEC and GEMINA-DEC (section L).

Contents

- A. What exists now
- B. The mapped-geometry model
- C. Geometry from an analytic map (1a)
- D. Geometry from vertex coordinates (1b)
- E. Geometry from polynomial coordinate fields (1c)
- F. De Rham maps, reconstructions and output on curved cells
- G. Non-diagonal Hodge star framework (shared by the three schemes)
- H. The three low-order Hodge stars
- I. Extrusion reconstructions on curvilinear grids
- J. Everything else
- K. Tests
- L. Downstream codes: HodgeLaplacianDEC, AdvectionModelDEC, GEMINA-DEC
- M. Documentation and order of work
- N. Decisions

---

## A. What exists now

- **One geometry**, `stag::RectilinearGeometry<Dim>`: per-axis uniform
  spacing, `is_orthogonal() == true`, all metric data from the per-axis
  `stag::AxisGrid` (`stag::detail::axis_grids()` is the one entry point for
  kernels that need positions). Primal- and dual-uniform layouts on bounded
  axes, the extrusion next to the irregular boundary cells and the
  high-order stars on periodic and bounded grids have landed (PRs #50,
  #52–#55).
- **The `Geometry` interface** (`include/declib/geometry/geometry.hpp`)
  already has what a mapped geometry needs to provide: `measure`,
  `coordinates`, `dual_placement`, `is_orthogonal`, `de_rham`,
  `de_rham_boundary`, `de_rham_exterior`, `pair_average` and `interpolant`.
  `DualPlacement` has `Circumcentric` and `Barycentric`; mapped geometries
  add `ReferenceCentre` (the images of reference cell centres, the
  default, N.3).
- **Hodge stars:** `HodgeScheme::Diagonal` (measure ratios times the sign
  stencil) and `HodgeScheme::HighOrder` (periodic rectilinear grids) are
  implemented; `Galerkin` is declared and throws. `HodgeOptions`
  (`include/declib/operators/hodge_star.hpp`) carries `sparse_from` (per
  primal cell dimension, which complex is the source of the sparse star)
  and the high-order star applies the opposite direction as a Krylov
  inverse: the mechanism this plan reuses.
- **Metric-free pieces**, unchanged on any geometry: `ExteriorDerivative`,
  `TopologicalPairing`, `Trace`, boundary d, the cubical cup product,
  `CovariantExteriorDerivative` with the trivial connection, essential
  condition bookkeeping.
- **Extrusion interior product** (MMP+09) with `Reconstruction::{Centered,
  Upwind, WENO3, WENO5}`, dimension split in index space on densities
  (value / measure), velocities as `Flux` (twisted (n−1)-form) or `Vector`
  (straight vector-valued 0-form, Cartesian components), velocity order
  2/4/6; `LieDerivative`, `SkewLieDerivative`, `DensityWeightedVelocity`,
  `VelocityGradient`, `ProxyReconstruction` are built on it or next to it.
- **Materials:** scalar or diagonal tensor coefficients, averaged over
  diamonds (`CoefficientAverage`), diagonal star only.
- **Downstream codes** (separate repositories, not reachable from the
  DecLib thread): `celdredsandia/HodgeLaplacianDEC` (Hodge Laplacian and
  eigenproblems), `celdredsandia/AdvectionModelDEC` (advection of scalar and
  bundle-valued forms), `celdredsandia/GEMINA-DEC` (differentiable DEC
  framework for Hamiltonian and metriplectic fluids with neural
  augmentation).

## B. The mapped-geometry model

All three descriptions in item 1 are the same object: a **map from the
reference grid to physical space**, `Phi: [0,1]^n x cells -> R^m`, given
cell by cell. DMStag stays the topology; the reference grid is the uniform
index grid (one unit per cell). Everything metric is then obtained by
pulling back to reference cells:

- a primal k-cell is the image of a reference k-cell (a unit square edge,
  face, ...); its integrals are reference integrals with the Jacobian
  `J = dPhi/dxi`;
- the **dual complex is the image of the reference dual complex**: the dual
  vertex of a primal n-cell is `Phi(cell centre)`, and dual cells are the
  images of the reference dual cells. A dual cell crosses several primal
  cells, so it is integrated piecewise, one piece per primal cell it meets
  (it has kinks at primal faces when `Phi` is only C0 across cells, as in
  1b and 1c). This is the default placement; the alternative places dual
  vertices at the physical barycentres of cells, faces and edges, with
  dual cells built from those points (N.3);
- the extended dual boundary cells are the images of the reference ones,
  so they lie on the curved boundary.

### B.1 Classes

A generic layer that is not tied to DMStag (so DMPlex can reuse it later),
and DMStag implementations:

```cpp
// include/declib/geometry/mapped_geometry.hpp
class MappedGeometry : public Geometry {
public:
    // Physical dimension m >= n (m > n: embedded manifolds, not implemented yet, N.10).
    virtual int physical_dimension() const noexcept = 0;
    // Map and Jacobian of one primal n-cell at reference points, on the device.
    // Kernels never call a host callback: the data they need is precomputed (B.3).
    const MetricData& metric() const;
    bool is_orthogonal() const noexcept override;   // true only when declared/detected (C.3)
    DualPlacement dual_placement() const noexcept override; // N.3: ReferenceCentre (default) or Barycentric
};

namespace stag {
template <int Dim> class AnalyticGeometry;   // 1a: Phi given as a function
template <int Dim> class VertexGeometry;     // 1b: vertex coordinates, multilinear cells
template <int Dim> class PolynomialGeometry; // 1c: CG Lagrange coordinates, degree 1..3
}
```

`VertexGeometry` is `PolynomialGeometry` of degree 1 with CG nodes, so 1b
and 1c share one implementation; `VertexGeometry` is a thin constructor
(N.2).

### B.2 Periodic axes

A map of a periodic axis jumps by the period (an annulus in angle: a jump
of 2π; a periodic channel: a jump of `L`). Every geometry takes a
per-axis period vector, as PETSc does with localized coordinates: the
coordinates of ghost cells across a periodic seam are shifted by the
period, so every cell sees a continuous map. Truly periodic surfaces
(a torus in R^3) need m > n and wait for N.10.

### B.3 Precomputed metric data

At creation the geometry evaluates `Phi` and `J` once, on the host for 1a
(a user callback) and on the device for 1b/1c (polynomial evaluation), and
stores on device, per primal n-cell (with one ghost layer):

- the physical coordinates of the cell's Lagrange or quadrature nodes,
- `J`, `det J` and `J^{-1}` at the tensor Gauss points of the cell
  (`q` points per axis, default `q = p + 2` with `p` the map degree, 3 for
  analytic maps; configurable),
- the measures of every primal and dual cell (the existing `measure()`
  `CellField`s), the dual-vertex coordinates (`coordinates(Dual)`).

Operators (stars, reconstructions, de Rham) read only these arrays. The
memory is `q^n` small matrices per cell, which is the price of exact
curved-cell integrals; a lighter mode that recomputes from the nodes for
1b/1c is an option for later.

### B.4 Orthogonal special case: stretched rectilinear grids

A separable map `x_a = f_a(xi_a)` is orthogonal: the circumcentric dual is
the image of the reference dual when `f_a` maps cell midpoints to
midpoints, and the existing diagonal star is consistent. This is the
"stretched tensor-product spacing" that the rectilinear plan deferred to
this task. It is offered as `AnalyticGeometry` with per-axis maps (or
`VertexGeometry` with per-axis coordinate arrays), with `is_orthogonal()`
true, so every operator that needs a diagonal star keeps working on
stretched grids (N.4).

### B.5 Orthogonal mapped grids (step 9)

Requested by Chris on 2026-12-08: treat orthogonal mapped grids as a
special case, so that the diagonal Hodge star works with materials there
and the other simplifications of orthogonality are used.

**What exists.** `Options::orthogonal` on `AnalyticGeometry` and
`PolynomialGeometry` declares that the columns of `J` are orthogonal;
creation checks it (largest cosine between columns at the quadrature
points) and `is_orthogonal()` then lets the diagonal star build. Nothing
else uses it: `pair_average()` throws on mapped geometries (no materials
with the diagonal star), the high-order stars throw, and every other
operator takes the general path.

**The structure.** On an orthogonal map `J = R diag(h_1, ..., h_n)` with
`R` a rotation (the unit tangents of the coordinate lines) and `h_a` the
Lamé coefficients. The metric is diagonal, the dual edge through a primal
face (between images of reference centres) is a coordinate line normal to
that face, and every metric quantity factors by axis. A separable map
`x_a = f_a(xi_a)` (stretched rectilinear, B.4) is the sub-case with `R = I`
and `h_a` depending on `xi_a` only.

**Proposed work** (one PR unless the review splits it):

1. **Materials with the diagonal star.** `GridMappedGeometry::pair_average()`
   for orthogonal maps: the point, arithmetic, harmonic and layered
   averages over each primal–dual diamond, with the curved quadrature of
   B.3 (weights `det J`). Diagonal tensors act on the components in the
   grid frame `R` (along the coordinate lines), so the pair weight of axis
   `a` is the average of `K_a`. Full tensors are accepted by the diagonal
   star when they are diagonal in the grid frame at every quadrature point
   (checked, else `TypeError` as now), and then act like a diagonal tensor.
2. **Diagonal star accuracy.** Measure-ratio stars with reference-centre
   duals (the images of the reference dual are orthogonal to the primal
   cells); tests of second order for `star` against the de Rham maps, of
   the Hodge Laplacian (Poisson) with and without a variable material on
   the annulus and a stretched box, and of agreement with the Galerkin,
   discrete geometric and metric-averaged stars to `O(h^2)`. The exact
   sparse codifferential and the assembled Hodge Laplacian then need no
   dense inverse and no mixed form.
3. **Boundary stars.** `BoundaryHodgeStar` with the diagonal scheme on the
   walls of orthogonal maps (the boundary faces are coordinate surfaces,
   so the surface metric is diagonal too), with materials.
4. **High-order stars on orthogonal maps** (O4: general orthogonal maps).
   The tensor-product PAM and SBP stars carry over to separable maps with
   1D metric factors per axis (each 1D deconvolution acts on densities
   relative to the mapped 1D measures); on general orthogonal maps the
   Lamé coefficients vary across axes, so the factors become functions of
   the transverse position, and the PR establishes the order (study, then
   implementation).
5. **Cheaper metric paths.** Where the general code applies `J`, `J^{-1}` or
   `det J`, orthogonal maps store `h_a` and `R` instead: the velocity
   conversion `J^{-1} X = diag(1/h) R^T X` of the extrusion, the flux
   measures, the Piola proxies, `VelocityGradient`, the de Rham maps of
   1-forms and (n-1)-forms. Same numbers up to round-off (a test), less
   memory (n + n^2 instead of n^2 per point for `J` and `J^{-1}`; only `h_a`
   for separable maps).
6. **Separable maps** (B.4) as a constructor: per-axis maps
   `f_a(xi_a)` (`AnalyticGeometry::separable`), with `R = I` and exact 1D
   metric data, XDMF `RectMesh` output and `declib.post` support.
   `PolynomialGeometry` throws for a declared orthogonality (O3).
7. **Checkpoints, Python, docs.** The orthogonal flag and the separable
   per-axis data in checkpoints; Python mirrors; a section of
   `structured-grids.rst` (what orthogonality enables, how it is declared
   and checked, measured rates); the diagonal star and material pages say
   which schemes accept which materials on which geometries.

**Decisions** (Chris, thread, 2026-12-08):

- O1. **Tensor frame:** diagonal-tensor components in the grid frame,
  along the coordinate lines.
- O2. **Detection:** declared and checked, no automatic detection.
- O3. **CG interpolants:** only analytic maps can be orthogonal.
  `PolynomialGeometry` throws when `orthogonal` is declared, because its
  cells are not actually orthogonal (its option goes away or throws;
  checkpoints of orthogonal analytic maps reload as non-orthogonal, as now).
- O4. **High-order stars:** on general orthogonal maps, not only separable
  ones (Lamé coefficients varying across axes; the design of the 1D
  deconvolutions with metric factors is part of that PR).
- O5. **Default scheme:** stays `Diagonal`.
- O6. **Split:** one PR for items 1-3 and 5-7, a second PR for item 4.

## C. Geometry from an analytic map (1a)

```cpp
struct AnalyticGeometry<Dim>::Options {
    // Phi: reference coordinates xi in [0, N_a] per axis -> physical x.
    std::function<void(std::span<const Real> xi, std::span<Real> x)> map;
    // Optional Jacobian dx/dxi (row-major m x n). If absent, a 6th-order
    // central difference of `map` with step chosen from the cell size (N.5).
    std::function<void(std::span<const Real> xi, std::span<Real> J)> jacobian;
    std::array<Real, Dim> period{};       // B.2; zero for non-periodic or no jump
    bool orthogonal = false;              // declare separable maps (B.4); checked numerically
    int quadrature_points = 3;            // per axis per cell (B.3)
};
```

Python: `dl.AnalyticGeometry(topology, map=f, jacobian=None, period=...)`
with `f` vectorized over an `(npoints, n)` NumPy array (called once at
creation, so speed does not matter).

Common maps ship as helpers and are used by the tests and examples:
sinusoidally perturbed grid (`x = xi + a sin(2 pi xi) sin(2 pi eta)`, the
standard curvilinear test), polar annulus sector, stretched tanh grids,
a 3D twisted channel.

## D. Geometry from vertex coordinates (1b)

- Input: a DMStag vector with `n` dofs per vertex (PETSc's coordinate DM
  for DMStag can hold exactly this), or a NumPy array on rank 0 / per rank.
- Cells: **multilinear** in reference coordinates. Edges are straight. In
  2D faces are planar. In 3D a quad face whose vertices are not coplanar is
  a bilinear (ruled) surface, not a plane; the request says "planar
  faces", so this is open (N.6): the default reads the face as the
  bilinear surface (the only choice that keeps cells watertight and
  `Phi` continuous; decided, N.6), and the star of section H.2 uses only face vector
  areas, which do not depend on that choice.
- Accuracy: Phi is C0 with jumps of `J` across cells, of size `O(h)`
  times the second derivatives of the underlying smooth map (smaller for
  smooth grids generated from a smooth map, `O(1)` for random
  perturbations). This matters for the extrusion (section I).

## E. Geometry from polynomial coordinate fields (1c)

CG only, degrees 1, 2 and 3 (N.7); DG coordinates were dropped in review.

- **CG, degree 1:** the vertex geometry of D.

- **CG, degree 2:** Lagrange nodes at vertices, edge midpoints, face
  centres and cell centres, which are exactly the DMStag strata: a
  coordinate DMStag with `m` dofs on every stratum stores it, with the
  usual halo exchange.
- **CG, degree 3:** two nodes per edge, four per face, eight per cell
  (`m` times 1, 2, 4, 8 dofs per stratum), in DMStag's per-stratum dof
  counts, with a fixed node ordering relative to the stratum orientation of
  `orientation.hpp` (so neighbours agree).
- Input from an analytic map (interpolation at the nodes, the usual way to
  build curved test meshes) and from arrays, in C++ and Python.
- Gauss–Lobatto nodes for degree 3 (for degree 2 they coincide with
  equispaced ones), N.7.

## F. De Rham maps, reconstructions and output on curved cells

### F.1 De Rham map

For a k-cell `sigma = Phi(sigma_hat)` with reference tangent vectors
`t_hat_1..t_hat_k` (unit axes of the reference cell, oriented by
`orientation.hpp`):

`R(omega)_sigma = int_{sigma_hat} omega(Phi(xi)) [J t_hat_1, ..., J t_hat_k] dxi`

with tensor Gauss quadrature on the reference cell. The tangents
`J t_hat` and, for the `FieldKind::NMinusOneForm` reading, the normal
`nu dA = cof(J) n_hat dA_hat` change at every quadrature point; this
replaces the constant-direction formulas of `RectilinearGeometry`.
Dual cells are integrated piecewise, one reference piece per primal cell
they cross. `de_rham_boundary` integrates over the images of the boundary
pieces of the extended dual cells (on the curved boundary), and
`de_rham_exterior` over the images of ghost cells, with ghost geometry from
the map extended beyond the domain (1a) or mirrored across the boundary
face in reference coordinates (1b/1c; the same mirror rule as the
rectilinear plan B.4).

Exactness checked by: Stokes' theorem for the de Rham map,
`d R(omega) = R(d omega)` to quadrature accuracy on every cell family
(primal, dual, boundary, exterior), which tests the orientations of the
curved tangents and normals.

### F.2 Measures and coordinates

`measure()`: lengths `int |J t_hat|`, areas `int |cof(J) n_hat|` (3D) or
`int |J t_hat|` (2D edges), volumes `int det J`. Dual cells by pieces.
Primal and dual volumes each sum to the domain volume (a test).
`coordinates(Primal)` are the vertex images, `coordinates(Dual)` the
images of reference cell centres.

### F.3 Proxy reconstruction and the interpolant

`ProxyReconstruction` gives point values from the lowest-order Whitney
reconstruction in reference coordinates, mapped by the pullback (the
covariant and contravariant Piola maps):

| degree | reference value | physical proxy at `x = Phi(xi)` |
|---|---|---|
| 0 | `a_hat` | `a_hat` |
| 1 | `u_hat` (Whitney 1-form) | `u = J^{-T} u_hat` |
| n−1 | `F_hat` (Whitney (n−1)-form) | `F = J F_hat / det J` |
| n | `rho_hat` | `rho_hat / det J` |

so tangents and normals vary with the point, as the request asks.
`ProxyLocation` gains `Nodes` (the coordinate nodes of each cell, for
plotting curved cells, F.4) in addition to `Cells` and `Vertices`.
`Geometry::interpolant` uses the inverse map (Newton on each cell, from
the nearest node) to find `xi` for a physical point.

### F.4 Checkpoints, XDMF and `declib.post`

- **Checkpoint:** geometry kind `"mapped"` with the coordinate field (CG
  nodes, degree, node family, periods); format version bump
  (coordinated with the rectilinear plan, which reserves v3 for another
  change). An analytic map cannot be serialized: it is saved as its CG
  interpolant of a chosen degree (default 2) and reloads as a
  `PolynomialGeometry`, or reloads as `AnalyticGeometry` when the caller
  passes the map again (N.8).
- **XDMF:** structured curvilinear topology (`2DSMesh`/`3DSMesh`) with
  explicit vertex coordinates; for degree 2–3 geometries the cells are
  subdivided (`p^n` linear sub-cells per cell) so ParaView shows the curves.
- **`declib.post`:** `MeshData` reads the mapped geometry, the plots draw
  curved primal and dual cells by sampling the map, and field plots use the
  Piola proxies of F.3.

## G. Non-diagonal Hodge star framework (shared by the three schemes)

### G.1 Options

`HodgeOptions` from the rectilinear plan (G.4 there) gains the new schemes:

```cpp
enum class HodgeScheme {
    Diagonal,          // measure ratios; needs is_orthogonal() (N.4)
    Galerkin,          // H.1, Whitney mass matrices
    DiscreteGeometric, // H.2, Codecasa–Specogna–Trevisan
    MetricAveraged,    // H.3, Toy–Nair
    HighOrder          // rectilinear grids; curvilinear later
};
struct HodgeOptions {
    HodgeScheme scheme;
    // ... rectilinear fields: order, variant ...
    std::array<std::optional<Complex>, 4> sparse_from{}; // per primal cell dimension ks
    int quadrature_points = 0;     // 0: the geometry's default (B.3)
    KSPOptions inverse_solver{};   // for the dense direction
};
```

`HodgeOptions` and `sparse_from` exist already (rectilinear step 4); this
adds the schemes and the two new fields.

### G.2 Direction and inverse

Each scheme defines a sparse matrix from either side of a primal–dual
pair (the construction applied to the primal cells, or the same
construction with the roles of the primal and dual complexes swapped,
H.1–H.3). For each pair, `sparse_from[ks]` selects which one is built; the
opposite direction is its exact inverse applied with KSP, so
`star star = (-1)^{k(n-k)}` and `codifferential = star^{-1} d^T star`
(up to sign) stay exact adjoints of `d`. Default `sparse_from`: `Primal`
for every pair and every curvilinear scheme (the classical choice: the
primal mass matrix is the sparse one), N.9. The high-order rectilinear
star keeps its own default rule.

### G.3 Assembly and application

- Galerkin and discrete geometric stars are **sums of
  cell-local matrices** (`S = sum_c P_c^T S_c P_c`, one small dense block
  per primal n-cell, or per dual n-cell for the swapped direction). They
  are computed by a Kokkos kernel from the metric data (B.3) and assembled
  with COO into `MATAIJKOKKOS` (exact sparsity: the dofs of the cells
  around each dof). The metric-averaged star is a point stencil and uses
  the same COO path.
- **Application** goes through the assembled matrix at first (`apply`,
  `apply_transpose` as `MatMult`/`MatMultTranspose`, so the capability
  contract holds with a matrix-free transpose of the assembled operator).
  A matrix-free cell-local kernel can come later if profiling asks for it.
- **Dense direction:** `KSPCG` with Jacobi (all three schemes are
  symmetric), tolerance and type from `inverse_solver`; `assemble()` throws `TypeError` as for every
  dense inverse; `apply_transpose` is a transpose solve.
- `is_diagonal()` false; `is_symmetric()` (new query) true for all three.

### G.4 Materials

All three schemes take a `Material` whose coefficient may now be a **full
symmetric positive definite tensor field** in the physical frame (on a
curvilinear grid even an isotropic medium does not stay diagonal in the
grid frame). It enters inside the cell integrals (H.1, H.2) or at the
metric points (H.3): `W_i . eps W_j` instead of `W_i . W_j`. Inputs: a
function of `x` evaluated at the quadrature points, or piecewise constant
per primal n-cell (for interfaces along cell faces); both are supported
(N.11). Reciprocal
materials (`1/eps`) use the inverse tensor. The existing diamond averages
(`CoefficientAverage`) stay for the diagonal star only.

### G.5 What stays diagonal-only

`SkewLieDerivative` (needs a diagonal star), the solvers' diagonal fast
path, and `Compose::assemble` of products with a dense inverse keep their
current checks; on curvilinear grids they throw a clear `TypeError` that
points to the alternatives (mixed formulations, J.3).

## H. The three low-order Hodge stars

For each: definition, both directions, degrees, material version, what it
reduces to on a uniform Cartesian grid (a sanity check in the tests), and
expected accuracy (to be measured).

### H.1 Galerkin star (Whitney forms)

- **Definition:** `S_ij = int_M W_i ^ star_eps W_j = int W_i . eps W_j dV`
  with `W_i` the lowest-order tensor-product Whitney forms (Q1 nodal,
  Nédélec edge and face elements of the first kind, piecewise constant)
  on the reference cell, pulled back by `Phi` (covariant Piola for
  1-forms, contravariant for (n−1)-forms, `1/det J` for n-forms), integrated
  with the Gauss points of B.3.
- **Degrees:** all `k = 0..n`. For `k = n` it is diagonal (`1/|cell|`);
  for `k = 0` it is the Q1 nodal mass matrix.
- **Swapped direction:** Whitney forms on the dual cells (the images of
  the reference dual cells, which are again hexahedral; the cut cells at
  a boundary are smaller hexahedra), integrated by pieces.
- **Material:** `eps` inside the integral.
- **Uniform Cartesian grid:** per axis across the cell, `[1, 4, 1]/6`
  (consistent mass) for directions the cell does not span, identity along
  the spanned ones.
- **Properties:** symmetric positive definite on any valid map.
  Not consistent for constant fields on generic (non-affine) hexahedra
  (the reason Codecasa et al. give for H.2); expected first-order local
  consistency there and second order on smooth maps.

### H.2 Discrete geometric star (Codecasa, Specogna, Trevisan 2016)

- **Definition:** on each primal n-cell, piecewise-uniform basis functions
  built from geometric vectors only: primal edge vectors `e_i`, face
  vectors `f_j` (integrals of the area normal), dual edge vectors and dual
  face vectors from the barycentric subdivision of the cell around its dual
  vertex. For example, for edges in the region `tau_j` of edge `j`:
  `w_i(p) = (e~_j / t_j) delta_ij + (I - T_j / t_j) e~_i / |v|`,
  `T_j = e~_j (x) e_j`, `t_j = e_j . e~_j`. The cell matrix is
  `S_ij = int_v w_i . eps w_j`, evaluated in closed form (the basis is
  constant on each sub-region). Defined for star-shaped polyhedra, so for
  any valid hexahedron.
- **Curved cells:** edge vectors are endpoint differences and face vectors
  depend only on the boundary curve, so they are exact for curved edges and
  faces (computed by quadrature from the metric data); the sub-region
  volumes `t_j / 3` come from these vectors. This makes it the natural
  scheme for 1b without deciding how a non-planar face looks (D).
- **Degrees:** the paper covers edges and faces in 3D (1- and 2-forms, both
  complexes). 0- and n-forms use the barycentric dual measures (diagonal).
  The 2D version (edges only, with `sum e_i (x) e~_i = |v| I`) is derived
  here and verified by the patch test (N.13).
- **Swapped direction:** the dual basis functions of the paper
  (`w^{e~}`, `w^{f~}`), which it defines on the same cell.
- **Material:** full tensors and bianisotropic couplings in the paper;
  we use symmetric `eps` only.
- **Properties:** symmetric positive definite and **exactly consistent
  for uniform fields** on any hexahedron (patch test). Uniform Cartesian
  reduction to be measured and documented.

### H.3 Metric-averaged star (Toy and Nair 2017)

- **Definition** (2D, from the paper): on the C grid, the contravariant
  flux component through a face from the covariant components on the
  edges: `u^1 = G^{11} u_1 + [G^{12} u_2]`, the diagonal metric at the
  face point and the cross term a four-point average of the other
  component's nearest neighbours, with weights that are mirror images of
  each other (A = H, B = G, C = F, D = E, all 1/4 by default), which
  makes the star symmetric and energy conserving; `sqrt(G)` averaged
  arithmetically to the staggered points.
- **Generalization (ours):** every degree in 1–3 dimensions with the k-th
  compound of the inverse metric times `sqrt(g)`: diagonal entries at the
  pair point, off-diagonal entries averaged over the nearest neighbours in
  each plane of two axes (four points per cross term in 2D and in each of
  the three planes in 3D). 0- and n-forms are diagonal (`sqrt(g)` ratios).
- **Swapped direction:** the same with the covariant metric `g_{ij}`
  (covariant from contravariant).
- **Material:** `eps g^{-1}` in place of `g^{-1}` at the metric points.
- **Properties:** reduces to the diagonal star on orthogonal grids;
  second order on smooth maps (the paper's measurements); symmetric;
  positive definite while the grid is not too skewed (to be checked: a
  diagonal-dominance bound in terms of `|g^{12}| / sqrt(g^{11} g^{22})`,
  documented, with a `TypeError` when violated at creation).

## I. Extrusion reconstructions on curvilinear grids

### I.1 Key fact: the interior product is metric free

`Phi^* (i_X alpha) = i_{X_hat} (Phi^* alpha)` with `X_hat = J^{-1} X`
the contravariant components. The extrusion of MMP+09 is therefore the
same discrete operation on the reference grid, applied to the cochain
(cochains do not change under the pullback) with the reference velocity.
For `VectorRepresentation::Flux` the velocity cochain is itself metric
free (face fluxes are the same numbers in both pictures). For `Vector`
(Cartesian components at vertices) the conversion `X_hat = J^{-1} X` at
the vertices is the only metric step.

This gives two ways to reconstruct, which differ only in where the
polynomials live:

### I.2 Reference-space pencil reconstructions (reuse)

Run the existing dimension-split centered / upwind / WENO3 / WENO5
kernels on the reference grid, with densities relative to the reference
measures and the reference velocity. Exact structure (conservation, the
energy identities, the Lie derivative and its Picard Jacobian) carries
over unchanged, and it costs nothing new. Accuracy: full order when
`Phi^* alpha` is smooth across cells, which holds for analytic maps (1a)
and smooth CG maps; for piecewise maps (1b, low-degree 1c) the pulled-back
density jumps by the jump of `J` across cells, which limits the order of
the wide stencils (to about 1–2 on 1b grids; measured in the tests).

### I.3 Block-stencil reconstructions (steps 8c, 8d)

The first draft of this section put the blocks in physical space. Step 8b
showed that the reference densities of every geometry are index-smooth
(the order loss on degree-1 grids came from the pointwise metric), so the
blocks live in the reference index space like the pencils, and they are a
choice on rectilinear grids too: `ExtrusionOptions::stencil`
(`ExtrusionStencil {Pencil, Block, Directional}`, default `Pencil`;
8d added `Directional`). As built in 8c:

- **Cells and polynomials.** For a target `T` and direction `b` the cells
  `T + b` have orientation `I = T + {b}`. Around a cell `C` of that
  orientation, the block is the `(2L+1)^n` cells of the same orientation
  at index offsets `-L..L` along every axis (`L = 1` or 2). The data are
  averages along the axes of `I` and point values along the others. The
  candidate `q_l` of level `l` is the polynomial of total degree `2l` in
  the index coordinates around `C` that matches the average of `C` exactly
  and the other cells of the level-`l` block in the least-squares sense
  (k-exact; `q_1` is the constant `alpha_C`). The maps from the cells to
  the coefficients are tabulated once per orientation and per wall shift.
- **Walls.** Blocks that would cross a wall are shifted inward along that
  axis (per axis, the smallest shift), so no candidate reads beyond the
  wall; the tables hold every shift. An upwind cell beyond the wall (inflow
  at a wall target) gives its exterior density (first order), like the
  pencil fallback.
- **Face value.** The density at `T`: the polynomial at the face of `C`
  along `b`, averaged over `T` along its own axes, at `T` along the others.
  Centered averages `q_2` of the two cells beside the face (bilinear,
  4-cell symmetric along `b`); Upwind is `q_1` of the upwind cell (as the
  pencil); WENO3 and WENO5 are the multi-resolution WENO of Zhu and Shu
  (JCP 2018) on the upwind cell with levels `{q_1, q_2}` and
  `{q_1, q_2, q_3}`.
- **Multi-resolution weights** (Zhu and Shu 2018): `p_1 = q_1`,
  `p_l = q_l / g_{l,l} - sum_{m<l} g_{m,l} / g_{l,l} p_m`, linear weights
  `g_{m,l}` proportional to `10^{m-1}`; `beta_l = sum_{1<=|a|<=2l} int_C
  (D^a p_l)^2` over the unit box around `C` (index units);
  `beta_1` from the `2^n` linear corner stencils `{C, C +- e_a}` with
  their own nonlinear weights (their 2D construction, in every dimension);
  `tau = (sum_{l<L} |beta_L - beta_l| / (L-1))^2`,
  `w_l ~ g_{l,L} (1 + tau / (beta_l + eps))`, `eps` scaled as for the
  pencils (`weno_epsilon` times the mean squared density difference along
  `b`). Frozen weights give the linear maps of the linearizations, exactly
  as for the pencils.
- **Velocity and product.** The velocity interpolation is unchanged. Above
  velocity order 2 the fourth-order average of `u^b a_b` over `T` takes the
  derivative of the density along each axis of `T` from the same
  polynomial (the weighted `p_l` of WENO, `q_2` for the upwind and
  centered schemes) instead of differences of neighbouring face values.
- **Not supported (TypeError):** face bounds, mixing ratios, smooth upwind
  switches, dual-hosted forms on grids with walls (cut cells), irregular
  layouts (uniform dual cells, shifted layouts), and bounded axes with
  fewer than `2L + 1` cells. Stencil width 3 for WENO5, 2 otherwise.
- **8d** (done) adds the Dumbser-Kaeser directional candidates as
  `ExtrusionStencil::Directional`: for WENO3 and WENO5 the `2n + 1`
  candidates of degree `2L` are the central block and the blocks shifted
  by `+-L` along each axis (clamped at walls), all exact on the upwind
  cell, weighted `lambda_s / (sigma_s + eps)^4` with `lambda = 1e5`
  (central) and 1, `sigma_s` the block indicator. Stencil width 3 / 5.
  Same restrictions as `Block`.

### I.4 Choice

Superseded in 8b/8c: there is no `ReconstructionSpace`. Every geometry
reconstructs in the reference index space (index-smooth densities, smooth
grid Jacobian from 8b), and the stencil shape is the choice
(`ExtrusionOptions::stencil`, I.3). `LieDerivative`,
`DensityWeightedVelocity`, `VelocityGradient` and the adjoint fiber terms
follow the interior product's scheme.

## J. Everything else

1. **Diagonal star on non-orthogonal grids:** rejected with `TypeError`
   (decided, N.4)
   (it is inconsistent there). The default scheme stays `Diagonal`, so
   curvilinear users choose a scheme explicitly and nothing changes
   silently (N.4).
2. **Boundary Hodge star** (`BoundaryHodgeStar`) on curved boundary faces:
   the codimension-1 version of each scheme (Galerkin with boundary
   Whitney forms, discrete geometric on
   faces, metric-averaged with the boundary metric), and `Trace`/natural
   data unchanged in structure. Natural conditions read the curved
   extended dual cells (F.1).
3. **Solvers with a dense star inverse:** `codifferential` and
   `hodge_laplacian` with a dense direction are matrix free (inner KSP).
   Recommended route, documented and shown in examples: the mixed form
   `[S, d^T; d, 0]` on a `MultiFormSpace` (as `examples/mixed_poisson`),
   which keeps every block sparse; with `fieldsplit` Schur preconditioning
   using the diagonal (lumped) star as the Schur approximation. The
   eigenproblem form (HodgeLaplacianDEC) is a generalized problem
   `d^T S d x = lambda M x` with sparse matrices, so SLEPc needs no inverse.
4. **Materials:** full tensor coefficients (G.4) and their checkpointing.
5. **Essential conditions on curved boundaries:** the de Rham map of the
   boundary trace with curved tangents (F.1); no change in the
   constrained-dof machinery.
6. **Connections:** unchanged: the Cartesian frame stays global on any
   mapped domain of R^n, so the connection stays trivial; a non-Cartesian
   frame (contravariant basis) is the non-trivial connection item already
   in `TODO.md`.
7. **Interpolant and post-processing:** inverse map (F.3, F.4).
8. **Python:** mirrors of the three geometries, the new schemes, options
   and the reconstruction space; NumPy callbacks for maps and materials.
9. **Performance:** metric data memory (B.3), assembled stars, KSP
   inverses: a benchmark entry in `performance-portability.rst`.
10. **DMPlex:** `MappedGeometry` lives in the generic layer, so the same
    stars work on hexahedral DMPlex meshes later; recorded in `TODO.md`.

## K. Tests

Same rules as always: dimensions 1–3 where meaningful (curvilinear needs
2–3; 1D maps are stretched grids), both grid mappings, both orientations,
periodic and bounded axes, at least 4 cells per axis, 1, 2 and 4 ranks.

1. **Geometry:** measures sum to domain volume and boundary area; Stokes
   for the de Rham map on all cell families; affine maps give exactly the
   rectilinear numbers; CG degree 2 reproduces quadratic maps exactly,
   degree 3 cubic ones; periodic seams (annulus) continuous; checkpoint
   round trip for each geometry kind.
2. **Star identities**, every scheme, every degree, both `sparse_from`
   choices: symmetry (where claimed), positive definiteness,
   `star star = ±1`, adjointness of `codifferential`, apply / assemble /
   transpose agreement, capability contract.
3. **Patch tests:** constant fields reproduced exactly by the discrete
   geometric star on random hexahedra; Galerkin and
   metric-averaged measured (not exact).
4. **Reductions on uniform grids:** Galerkin `[1,4,1]/6`, metric-averaged =
   diagonal, discrete geometric measured; documented table.
5. **Convergence:** star of the de Rham map against the de Rham map of
   the continuum star, Hodge Laplacian and Poisson (primal- and
   dual-hosted, essential and natural conditions) on the perturbed-sine,
   annulus and twisted-channel maps, for 1a, 1b (from the same maps, and
   randomly perturbed) and CG 2/3, with both dual placements; rates recorded in the docs, target 2 on
   smooth maps (this closes the `TODO.md` item "Hodge Laplacian and
   Poisson converge at second order on a curvilinear grid").
6. **Materials:** constant tensor material reproduces a linear change of
   variables; discontinuous material along cell faces.
7. **Extrusion:** `interior_convergence` gains `--geometry` (map choice,
   kind) and `--space reference|physical`: rates of every reconstruction
   and velocity order for k = 0..n, with both WENO stencil options;
   conservation and energy identities; both spaces agree with the current numbers on rectilinear grids.
8. **Python:** mirrors, NumPy maps, checkpoint load in `declib.post`.

## L. Downstream codes: HodgeLaplacianDEC, AdvectionModelDEC, GEMINA-DEC

These live in their own repositories, which this DecLib thread cannot
read or write; each item is done in a thread with that repository
attached, after the DecLib steps it depends on are merged.

**HodgeLaplacianDEC** (after M steps 1–6):
- input options for the three geometry kinds and the common maps of C;
- the Hodge star scheme and `sparse_from` per pair as run options;
- convergence tests of the Hodge Laplacian source problem and of the
  eigenvalues (k = 0..n, essential and natural conditions) on each map,
  each scheme, against manufactured solutions and known spectra (annulus
  Laplacian eigenvalues, Bessel zeros);
- examples: annulus, perturbed square/cube, curved channel; plots with
  `declib.post`.

**AdvectionModelDEC** (after M steps 1–3, 7–8):
- the same geometry options; reconstruction space option;
- convergence tests: translation and rotation (solid body on an annulus)
  for scalar and bundle-valued forms, all reconstructions and velocity
  orders, both reconstruction spaces; conservation to round-off;
- examples: rotation on an annulus, deformational flow on a perturbed grid.

**GEMINA-DEC** (after M steps 1–8; scope confirmed, N.16):
- curvilinear meshes in its model configurations;
- structure checks on curvilinear meshes: energy (Hamiltonian) and
  entropy (metriplectic) conservation to round-off need symmetric stars,
  which all three schemes are;
- differentiability: adjoints of the new stars including the dense
  inverse (transpose solves), and, if wanted, derivatives with respect to
  the geometry (mesh node positions or map parameters);
- a convergence test and an example per model on a curvilinear mesh.

## M. Documentation and order of work

Documentation as `AGENTS.md` asks, in the pull request of each step:
`structured-grids.rst` (mapped geometries, the dual as image of the
reference dual, periodic seams, diagrams of curved primal/dual cells in
`make_figures.py`), `linear-operators.rst` (the three stars, both
directions, the uniform-grid reduction table, measured rates, materials),
`products.rst` (extrusion in reference and physical space, block stencils),
`boundary-conditions.rst` (curved boundaries), `checkpointing.rst` and
`post-processing.rst`, `pairings.rst` (inner products from the new stars),
README status list, `testing.rst`, `architecture.rst` (`MappedGeometry`).

Each step is its own pull request on a new branch:

1. `MappedGeometry` + `AnalyticGeometry`: metric data, measures, de Rham
   (all variants), interpolant, stretched orthogonal maps (B.4), Python,
   checkpoint (interpolant save), K.1. **Done.** As built: dual vertices are
   images of reference centres (`DualPlacement::ReferenceCentre`); the
   checkpoint saves geometry kind `"analytic"` (reference grid, `orthogonal`,
   a map fingerprint checked on loading, and the degree-2 coordinate nodes
   in `coordinates/<stratum>`) without a format bump, and reloads only with
   the map until step 2 adds `PolynomialGeometry`; the XDMF curvilinear mesh
   (`2DSMesh`/`3DSMesh`, unsubdivided) came with it; measures and de Rham
   maps are computed on the host from batched map calls, and the device
   metric arrays of B.3 move to step 3, where the stars first need them;
   `declib.post` raises `ValueError` on mapped meshes until step 2.
2. `PolynomialGeometry` (CG degrees 1–3, `VertexGeometry`), the
   barycentric dual placement, periodic seams, Piola
   proxies, XDMF curvilinear output, `declib.post` curved plots, K.1, K.8.
   **Done.** As built: `stag::GridMappedGeometry<Dim>` holds what every
   mapped structured geometry shares (reference grid, measures, de Rham
   maps, interpolant, barycentric duals), with `AnalyticGeometry` and
   `PolynomialGeometry` supplying the map; nodes are replicated on every
   rank; beyond a wall the CG map is extended by point reflection
   (`2 Phi(xi_w) - Phi(xi*)`); barycentric dual cells are unions of
   multilinear patches through face barycentres, one per primal n-cell
   crossed, on every mapped geometry; checkpoints add geometry kind
   `"polynomial"` (`degree`, `nodes`) and `dual_placement`, still format
   version 2; an analytic mesh reloads without its map as the degree-2
   interpolant of its saved coordinates. Deferred to `TODO.md`: XDMF
   subdivision of curved cells together with `ProxyLocation::Nodes`
   (the XDMF mesh joins vertices with straight edges), distributed node
   storage (with B.3 in step 3), and the interpolant, proxies and
   `declib.post` reading barycentric dual cells at the reference centres
   (`O(h^2)`).
3. Star framework (G) and the Galerkin star, both directions, materials,
   KSP inverse, contract; K.2–K.6 for Galerkin. **Done.** As built:
   `HodgeOptions` gained `quadrature_points`, `inverse_solver` and
   `galerkin()`; the star is assembled once on the host
   (`src/stag/galerkin.cpp`) from batched Jacobian calls, so the device
   metric data of B.3 stays deferred (with distributed CG nodes); the
   stored star is `D M` (pairing signs times the SPD mass matrix), so the
   inverse direction flips the signs and solves with `M` by CG with
   Jacobi (`KSPOptions` gained `ksp_type` and `pc_type`,
   `LinearSolverOptions` `ksp_type`), and `is_symmetric()` is not added;
   in dual cells
   cut at a wall the Whitney functions of the extended boundary cells are
   merged into the inner ones (constant extension), so the star stays SPD,
   exact for constants and linear, first order in the max norm next to
   walls; materials are scalar or diagonal tensors (full tensors stay in
   step 6) and the inverse direction inverts the star of the reciprocal
   material (`star_w^{-1} = star_{1/w}`, as for the diagonal star); with
   barycentric duals the dual-sourced direction uses the reference dual
   boxes (`O(h^2)`). Measured: star second order on periodic curved maps,
   first order (max) next to walls; Poisson 1.8–2.1 on curved maps (both
   hostings).
4. Discrete geometric star (including the 2D derivation). **Done.** As
   built: `HodgeScheme::DiscreteGeometric` / `HodgeOptions::discrete_geometric()`,
   assembled on the host (`src/stag/discrete_geometric.cpp`) into the same
   `D M` form as the Galerkin star (CG + Jacobi inverse, reciprocal material
   for the inverse direction). The 2D edge construction uses
   `b_r = rot(C - m_r)` with `sum b a^T = V I`, exact on any quadrilateral.
   The swapped direction is the same construction on dual cells (dual
   edges/faces as the source, primal partners as targets), not the paper's
   dual basis. With curved cells or barycentric duals the partner vectors
   need not satisfy `sum b a^T = V I`, so corners of the partner pieces
   are moved by zero-sum offsets that cancel between neighbouring cells:
   edge points to chord midpoints (half dual edges in cut cells: their wall
   end), and a face-local correction of the 3D edge type from the face's
   defect tensor. The 3D edge type is then exact on any hexahedron; the 3D
   face type only where faces are planar (a twisted face's defect cannot be
   cancelled face-locally; a global solve is in `TODO.md`), and cut dual
   faces are not corrected. Dual cells cut at a wall use only domain dofs,
   with the dual vertex on the wall. Degrees 0 and `n` are diagonal (measure
   ratio times the material averaged over the octant volumes). Materials
   are scalar or diagonal tensors evaluated per region (or per primal cell
   for piecewise-constant ones). Uniform reduction: 2D edges
   `[1, 6, 1]/8`; 3D edges `1/2` on the edge, `1/12` (x4) and `1/24` (x4);
   3D faces `[1, 4, 1]/6`; identity at degrees 0 and `n`. Measured: star
   1.5–2.2 periodic curved maps, 1.15–1.96 on the annulus (walls);
   Poisson 1.97–2.28. `is_symmetric()` still not added.
5. Metric-averaged star. **Done.** As built:
   `HodgeScheme::MetricAveraged` / `HodgeOptions::metric_averaged()`,
   assembled on the host (`src/stag/metric_averaged.cpp`) into the `D M`
   form of the other two stars (CG + Jacobi inverse, reciprocal material
   for the inverse direction). Diagonal entries are the diagonal star's
   measure ratio times `sqrt(G_A G_{A^c} / g)` at the pair centre (so it
   is exactly the diagonal star on orthogonal grids); cross terms couple
   source cells that swap one axis and share a source `(k+1)`-cell `U`,
   weight `1/4 |U| kappa_AB(x_U) / (|a| |b|)` with `kappa` the compound
   inverse metric times `sqrt g` read from the Jacobian at `U`'s centre
   (not Toy and Nair's averaged `sqrt G`). The swapped direction is the
   same formula on the dual source cells (equivalent to the covariant
   form by Jacobi's complementary minors). Walls: boxes cut at the walls,
   weight 1 when the other face of `U` is an extended boundary cell.
   Exact for uniform fields on affine maps (periodic and bounded).
   Positivity: diagonal dominance of the scaled matrix proves it but fails
   on the 3D perturbed test map (1.24), so the check falls back to a
   Lanczos estimate of the smallest scaled eigenvalue (TypeError below
   `1e-3`; 0.48 there). Materials: scalar or diagonal tensor on the
   Galerkin proxies, functions at box centres, piecewise-constant averaged
   over the overlapped cells. Measured: star 1.4-2.05 periodic (3D on 12 to
   24 cells), walls first order; Poisson 1.84-2.19.
6. Boundary stars on curved boundaries, full tensor materials, mixed-form
   solver documentation and example (J.2–J.4). **Done.** As built:
   `BoundaryHodgeStar::create(space, HodgeOptions)` (and
   `BoundaryInnerProduct`) take the three schemes on any rectilinear or
   structured mapped geometry (`src/stag/boundary_star.cpp`): the sum over
   boundary faces of the face's own `(n-1)`-dimensional star with the
   surface metric `J_F^T J_F`; the boundary top degree and the discrete
   geometric / metric-averaged 0-forms stay the diagonal ratio (every 2D
   boundary star of those two). Sparse cases: Galerkin Q1 nodal and edge
   mass matrices (0-forms; 1-forms in 3D), discrete geometric 1-forms in 3D
   per face cell with `b = nu x (c - m)` in the chord plane, metric-averaged
   1-forms in 3D (physical ratio times `sqrt(g_pp g_qq / g)` per face piece,
   `-g_pq / (4 sqrt g)` per face cell). The primal-hosted side is always the
   sparse one (`sparse_from` does not apply); the dual-hosted side is
   `(-1)^{k(n-1-k)} M^{-1}` by CG + Jacobi, not assembled. Global indices of
   the boundary values come from an allgather of the cell keys (the
   boundary is small). Fixed on the way: the extended dual boundary cells of
   mapped geometries were measured on the reference plane of the ghost dual
   vertex (`h/2` outside the wall), a first-order error on curved walls
   (the diagonal boundary star on the annulus converged at 0.9); they are
   now measured in the wall plane, like `de_rham_boundary`. Full tensors
   (J.4): `n(n+1)/2` components (upper triangle row-major, physical frame),
   `Material::matrix()` (SPD check, matrix inverse for `reciprocal()`),
   every kernel reads the `n x n` matrix; diagonal star and `pair_weights`
   throw `TypeError`; checkpoints through `cell_values` / `from_form` with a
   trivial bundle of rank `n(n+1)/2` (no format change). Mixed form (J.3):
   `examples/curvilinear_mixed_poisson.{cpp,py}` and a section of
   `solvers.rst`: PETSc's `selfp` Schur preconditioner is the lumped star
   (`diag(A00)`), no new API; GMRES + Jacobi on the `D M` block. Measured:
   boundary inner products 1.96-2.14 on curved non-orthogonal faces;
   mixed Poisson rate 1.98, 1 outer, 10-12 Schur and 13-15 inner
   iterations.
7. Extrusion in reference space on mapped grids (I.2), velocity
   conversion, Lie derivative; K.7 (reference). **Done.** As built:
   `GridMappedGeometry::reference_geometry()` (a cached
   `RectilinearGeometry` on the same topology, also in Python) supplies the
   reference measures and axis grids to the unchanged extrusion kernel.
   Vector velocities: a table of `J^{-1}` at every ghosted point of `X`, read
   where the kernel reads `u^b` (one choke point, so apply, assembly,
   transposes, the frozen and mixed paths and the adjoint fiber term all get
   it); dual vertices beyond a wall are on the wall for the values and at the
   ghost centre for the exterior values (as `de_rham_exterior` integrates
   them), so the table and the flux measures come in two copies. Fluxes:
   the pull-back of `i_X vol` is `i_{X^} det J vol^`, so the velocity
   measures are `|f^| det J` at the face centre (whole centre for cut dual
   faces, read whole by the kernel): a second-order conversion that caps
   velocity orders 4 and 6 at 2 for fluxes on curved maps (in `TODO.md`).
   WENO weights see the reference densities, so on a scaled rectilinear map
   only the linear reconstructions reproduce `RectilinearGeometry` exactly.
   The gradient fiber term stays with `VelocityGradient` in step 8.
   Measured (2D, 32 to 64, velocity order 4, vector): centered 1.9-2.0 and
   WENO5 4.5-4.6 on the perturbed map (eps 0.1), WENO3 1.8-2.1 there
   (weights switching on the metric up to 64 cells, 2.8 from 64 to 128);
   annulus with walls 2.0-2.8 / 2.3-2.7 / 2.6-3.4.
8. Physical-space block-stencil reconstructions (I.3), both WENO stencil
   options, velocity gradient,
   density-weighted velocity; K.7 (physical). Split in pull requests (Chris, 2026-12-08): 8a the velocity
   gradient and the fourth-order face density; 8b the smooth grid Jacobian
   of the velocity conversions; 8c multi-dimensional k-exact block stencils
   with the multi-resolution WENO (default); 8d the directional WENO
   (Dumbser-Käser). Step 9 deletes this file. Chris first dropped the block
   stencils for 8b, then brought them back the same day for the cross terms
   of strongly deforming flows in 2D and 3D; they are selectable on
   rectilinear grids too, not only through the physical reconstruction
   space.
   **8a done.** As built: `VelocityGradient` differences the Cartesian
   components of the Piola proxy on the reference axis grids and applies
   `d_c X^a = sum_b d_xi_b X^a (J^{-1})_{bc}`, `J` at the target's reference
   centre (the matrix gains the off-diagonal `c != b` entries). Exact for
   affine `X` on affine maps; second order on smooth maps, 1.5-1.7 in max
   norm at the annulus walls (1.8 on an identity-mapped box: one-sided
   differences of the proxy). The fourth-order face density works on the
   reference grid: `X(T) = int_T^ f^ / rho`, so the windows need reference
   averages of the physical density; `R / M = <rho J> / <J>`, corrected by
   `- sum_c w_c^2/12 d_c rho d_c <J> / <J>` per cell (three cells per axis,
   centred or one-sided; exterior cells too), a linear map of `rho` chained
   into the Jacobian. Needs stencil width 3 on mapped geometries (the
   correction's neighbours of the window cells stay in the ghosted box, so
   the result does not depend on the partition). Measured (16 to 32): 3.9
   on the perturbed map, 3.7 on the annulus with and without exterior
   values; 2.0 on the perturbed map without the correction.
   **8b done.** As built: on vertex grids the extrusion was first order
   (WENO5 0.9-1.0), and the cause was the pointwise Jacobian at the
   velocity points and face centres, which jumps between elements, not the
   reconstruction: the cochains over reference measures are smooth samples.
   `GridMappedGeometry::grid_jacobian()` (Python `grid_jacobian`) takes
   sixth-order differences of the map along the reference axes on
   `PolynomialGeometry`, seven points centred or shifted inside at walls,
   and `jacobian()` on `AnalyticGeometry`; the `J^{-1}` and `det J` tables
   of the interior product and `VelocityGradient` read it. Measured on the
   degree-1 interpolant (eps 0.1, 2D, 32 to 64, vector, order 4): centered
   1.9-2.0, WENO3 1.8-2.1, WENO5 4.3, the rates of the analytic map.
   **8c done.** As built (I.3): `ExtrusionOptions::stencil`
   (`ExtrusionStencil {Pencil, Block}`), tables in `src/stag/block_tables.*`
   (constrained least squares in long double per averaged mask, level and
   wall shift; indicator matrices), block plans next to the pencil plans in
   `src/stag/interior.cpp` (every action, transpose, assembly and mixed
   operator has a block branch; separate kernel launches keep the pencil
   kernels' stack small). Upstream exterior cells along `b` are inflow
   data; elsewhere blocks shift inward. Measured (velocity order 6,
   periodic): centered 4.0 (the `q_2` average is the four-cell centred
   interpolation), WENO3 3.0 (2.8-2.9 in 3D), WENO5 5.0 in 2D and 4.6-4.7 in 3D (16 to 32);
   open 2D box with inflow data, WENO3: `i_X` 3.0-3.3 and `L_X` 2.4-2.6
   (pencils 1.9-2.1 and 1.0-1.5), WENO5: `L_X` 2.8-5.2. Perturbed map and
   its cubic interpolant: WENO5 above 4 from 32 to 64 (3.9 from 16 to 32).
   **8d done.** As built (I.3): `ExtrusionStencil::Directional`, a
   candidate loop over the `2n + 1` shifted blocks in the block plan
   (cells gathered once through an offset map, at most 425 cells for WENO5
   in 3D); the tables of `Block` with every shift. Measured: the rates of
   `Block` on smooth data (central weight `1e5`), periodic 2D WENO5 4.8-5.0,
   WENO3 2.9-3.0; open 2D box WENO5 `i_X` 2.6-5.4 and `L_X` 2.8-5.2. A square
   advected diagonally: overshoots 7-9% of the jump at the corners
   (MR-WENO blocks 2-7%, pencils below 0.2%); sector candidates are in
   TODO.md.

Steps 3–5 and 7–8 are independent once 1–2 are in. Downstream items (L)
follow the steps they list.

9. Orthogonal mapped grids as a special case (B.5): materials with the
   diagonal star (`pair_average()` on orthogonal maps), diagonal boundary
   stars, high-order stars on general orthogonal maps, the cheaper metric paths,
   separable-map constructors, checkpoints, Python and docs. Added by Chris
   on 2026-12-08; his decisions O1-O6 in B.5 (two PRs: item 4, the
   high-order stars on general orthogonal maps, is the second). Analytic
   maps only: `PolynomialGeometry` throws for a declared orthogonality. The
   second PR deletes this file and updates `TODO.md`.

   **First PR done.** As built: `src/stag/diamond_average.hpp` holds the
   diamond averages for both geometries (a map hook gives the image point,
   `|det J|` and the grid frame; identity on rectilinear grids), and
   `GridMappedGeometry::pair_average()` uses it on orthogonal maps
   (reference quadrature weighted by `det J`, piecewise-constant materials
   read at the image of the reference cell centre). Diagonal tensors are
   rotated to `R diag(K) R^T` in the Galerkin, metric-averaged and discrete
   geometric kernels (the last inverts the map by Newton from the cell's
   reference centre to find the grid frame at a physical point). The
   diagonal star takes a full tensor where `R^T K R` is diagonal to `1e-8`
   relative, else `TypeError` (from `pair_weights()`); the high-order star
   still refuses full tensors. `PolynomialGeometry` lost its `orthogonal`
   option and `VertexGeometry` throws on `ReferenceGrid::orthogonal`.
   Closed-form metric (item 5): `inverse_jacobian()` (`diag(h)^{-2} J^T`) in
   the interior product table and `VelocityGradient`, compound matrices of
   `J^{-T}` and `det J = prod h` in the Piola matrices; equal to the general
   path to 1e-13. The memory reduction (storing `h` and `R`) needs a kernel
   layout per geometry kind and is in `TODO.md`. Boundary stars take no
   material for any scheme, so item 3 reduces to the existing diagonal
   boundary star on orthogonal maps (exact perimeters on separable maps);
   materials on boundary stars are in `TODO.md`. Separable maps:
   `AnalyticGeometry::separable()` (sixth-order difference derivative by
   default, `f' > 0` checked), exact measures of primal cells and
   reference-centre duals, `vertex_planes()`, checkpoint attributes
   `separable` and `vertex_planes_x/y/z`, XDMF `2DRectMesh`/`3DRectMesh`.
   Measured: Poisson with variable scalar and radial–azimuthal tensor
   materials, diagonal star, 1.9–2.0 on the annulus (8 -> 16), 1.7–2.0 on
   the cylindrical shell (6 -> 12, coarse), 2.0 (2D) and 1.9 (3D) on
   stretched boxes; separable measures equal the general map's to 1e-7 (its
   quadrature) and the finite-difference variant's to 1e-14.

## N. Decisions

Chris answered every question in review on 2026-12-07:

1. **Stars:** the Galerkin, discrete geometric and metric-averaged stars.
   The barycentric star is **dropped**, because it is not symmetric in
   general.
2. **1b and 1c share one class:** `VertexGeometry` is a thin constructor of
   `PolynomialGeometry` (degree 1, CG).
3. **Dual vertex placement:** both are provided, images of reference cell
   centres (default) and physical barycentres of cells, faces and edges.
4. **Diagonal star on non-orthogonal grids:** rejected with `TypeError`;
   stretched (orthogonal) maps keep it, and the default scheme stays
   `Diagonal` (no silent change of scheme).
5. **Jacobian of an analytic map:** optional, a 6th-order central
   difference when absent.
6. **Faces in 1b (3D):** multilinear cells (bilinear faces), so the
   geometry stays watertight.
7. **Coordinates:** CG only, degrees 1, 2 and 3; DG is dropped.
   Gauss–Lobatto nodes for degree 3.
8. **Checkpointing an analytic map:** as proposed, its CG interpolant
   (degree 2), reloaded as `PolynomialGeometry` unless the map is passed
   again.
9. **Default `sparse_from`:** `Primal` for every pair and every curvilinear
   scheme, as proposed.
10. **Embedded surfaces (m > n), multi-block grids, cubed sphere:** out of
    scope for now; the interface keeps `physical_dimension()` and
    `TODO.md` lists them.
11. **Material input:** both a function of `x` at quadrature points and
    piecewise constant per primal n-cell.
12. **Barycentric star symmetry:** moot, the star is dropped (1).
13. **Discrete geometric star in 2D:** derive it and verify it by the patch
    test.
14. **Multi-dimensional WENO:** both, multi-resolution WENO (Zhu and Shu, J. Comput. Phys. 375, 2018; first written here as Zhu–Qiu;
    default) and Dumbser–Käser directional stencils, as options.
15. **Default reconstruction space:** as proposed, reference for analytic
    and smooth CG maps (degree 2 and 3), physical for vertex geometries,
    user can override.
16. **GEMINA-DEC:** the items in section L, without shape derivatives.
