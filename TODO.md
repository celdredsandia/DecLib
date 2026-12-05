# TODO

Remaining work on DecLib++, roughly in the order it is expected to happen.
Each item says what is missing and how to know it is done. When you finish,
start or discover an item, update this file in the same pull request, and
move finished capabilities into the status list of `README.md` (see
`AGENTS.md`).

Interfaces that are declared but not implemented throw when they are built:
`HodgeScheme::Galerkin` and `HodgeScheme::HighOrder`,
`CovariantExteriorDerivative` with a connection whose transport is not the
identity, wedge products with twisted arguments, and `Backend::Plex` spaces.

## GPU verification

Everything runs through Kokkos and `VECKOKKOS`/`MATAIJKOKKOS`, but it has
only been tested on the OpenMP backend.

- Build PETSc with a CUDA or HIP Kokkos backend and run the full CTest suite
  (C++ on 1, 2 and 4 ranks, pytest, examples).
- Fix whatever host/device assumptions that exposes.
- Fill in the table of tested backends and benchmark results that
  `docs/user-guide/performance-portability.rst` leaves as a `todo`.

Done when: the full suite passes on a GPU backend, and the docs list the
tested backends with timings.

## Wedge products involving twisted forms

Only the straight ∧ straight cubical cup product exists. Products of
straight with twisted forms and of twisted with twisted forms live on
different complexes and need a design. Chris wants to design these together
before any code is written.

Done when: the agreed schemes are implemented as `WedgeScheme`s, with tests
of the identities each one claims (Leibniz rule, graded commutativity,
associativity where they hold) and their convergence rates.

## Non-diagonal Hodge stars

- `HodgeScheme::Galerkin`: the mass matrix of tensor-product Whitney forms on
  each cell. It is symmetric positive definite on any mapped geometry, and
  its inverse is a solve.
- `HodgeScheme::HighOrder`: wider-stencil, higher-order stars.
- The same schemes for `BoundaryHodgeStar` (codimension-1 Whitney forms on
  the boundary faces).

Done when: both build on uniform and mapped geometries, the Galerkin star is
symmetric positive definite, the inverse goes through `KSP`, and the Hodge
Laplacian built from them converges at the expected order.

## Material boundary star

`HodgeStar` takes a `Material` (diagonal, scalar or diagonal tensor), and the
weighted codifferential, Hodge Laplacian and mass take a `MaterialSet`.
`BoundaryHodgeStar` has no material version yet: it needs the diamond
average on the codimension-1 boundary diamonds (a primal boundary cell times
its boundary dual cell, made of one part per boundary face), so weighted
natural data can be converted the same way as now.

Done when: `BoundaryHodgeStar::create` takes a `Material`, with the boundary
analogues of the identities in `test_material.cpp`. Materials on DMPlex
need `Geometry::pair_average` on simplicial diamonds.

## Rectilinear and mapped geometries

`stag::UniformGeometry` is the only geometry. Still to do:

- rectilinear geometry, with tensor-product (non-uniform) spacing;
- mapped (curvilinear) geometry from a smooth map of the reference grid.

Both keep the `Geometry` interface. Mapped geometries are not orthogonal,
so they need the Galerkin star.

Done when: the Hodge Laplacian and Poisson solves converge at second order
on a curvilinear grid.

## Non-trivial connections

`TrivialConnection` and `CovariantExteriorDerivative` exist: every geometry
is a domain of R^n and bundle-valued forms use the global Cartesian frame, so
parallel transport is the identity and d∇ acts componentwise. Connections
are passed to `DiscreteManifold::create`. Still to do, once a frame can vary
from cell to cell (curved surfaces on `DMPlex`, or a non-Cartesian frame
chosen on purpose):

- a `Connection` with stored transport matrices (`TransportField`) and its
  curvature;
- `CovariantExteriorDerivative` for non-identity transport.

Done when: d∇ ∘ d∇ = 0 holds to round-off for flat non-trivial connections,
and the curvature matches the continuum curvature for non-flat ones.

## Unstructured grids on DMPlex

Nothing above the backend layer refers to `DMStag`.
`docs/user-guide/unstructured-grids.rst` has the design:

- topology from the `DMPlex` Hasse diagram, with CSR incidence on device;
- simplicial or polyhedral geometry with circumcentric or barycentric duals;
- a `FormSpace` with a `PetscSection` on one depth stratum;
- kernels as sparse loops over the incidence;
- `BoundaryRegion::label` for labelled boundaries;
- `CheckpointFile` for DMPlex meshes (PETSc's `DMPlex` HDF5 viewer), which
  throws `TypeError` for them now.

Done when: the structured-grid identity and convergence tests (d∘d = 0,
Stokes, adjointness, Hodge Laplacian and Poisson convergence) pass on
simplicial meshes.

## Interior product refinements

- With velocity order 4 or 6, the product u^b α̂_b is averaged to fourth
  order, which caps WENO5 at fourth order asymptotically for k ≥ 2. The
  fifth-order term still dominates on practical grids. A sixth-order product
  correction would remove the cap.
- The Lie derivative of a top-degree form, d i_X α, converges more slowly
  than i_X α on coarse grids, because it differences the WENO error.
  Investigate whether a different splitting helps.
- The Jacobian of `LieDerivative` with WENO is the Picard linearization
  (weights frozen). The exact Jacobian, with the derivative of the WENO
  weights, is not implemented yet; it would give Newton's method quadratic
  convergence in implicit WENO advection.

- The fiber term of the Lie derivative on tangent and cotangent bundles
  (`VelocityGradient` at the cell center times the cochain value) is second
  order, which caps WENO at second order for non-affine velocities on those
  bundles. A fourth-order cell average of G T is left. On non-periodic
  grids `VelocityGradient` uses one-sided stencils through the three
  nearest cell centers at the boundary (exact for affine X, second order),
  and `ProxyReconstruction` weights dual half cells so that cell-center
  values stay exact for affine fields there.
- Inflow data (exterior values) work for forms hosted on either complex.
  On dual-hosted forms the cut boundary cells are closed by boundary fluxes
  (inflow data on inflow faces, extrapolation on outflow faces) and are
  first order relative to the values of k-forms, k >= 1; a closure that
  keeps the scheme's order on the half cells (for example one-sided
  stencils on the cut cells) is left. At outflow faces WENO3 falls back to second-order
  extrapolation and WENO5 to its third-order substencil; one-sided stencils
  of full order would lift the consistency there. AdvectionModelDEC
  measures the effect on an open box: a translated sine reaches L2 order 3.5
  and L-infinity order 3 with WENO5 for 1- and 2-forms (an O(h^3) error in
  the outflow strip), and 2.3 to 2.5 in L-infinity with WENO3.
- `SkewLieDerivative` (the energy-conserving split form with SAT or strong
  inflow) supports only primal-hosted 0-forms on non-periodic grids. For
  k-forms whose cells extend along an axis, extrapolating the exterior
  values constantly along it keeps the summation-by-parts identity but is
  zeroth order locally, and a linear extrapolation makes the boundary form
  indefinite. A closure for them (a boundary-modified energy norm, or
  boundary-adapted centered stencils) is left.

Done when: WENO5 measures fifth order for every degree in
`declib_interior_convergence` on grids up to 128 cells (64 in 3D).

## Checkpointing and plotting output

`CheckpointFile` saves meshes and forms (single values and time series) to
HDF5, `ProxyReconstruction` gives point values of k-forms, and
`write_xdmf` describes the output for ParaView and VisIt; `declib.post`
reads the files in Python with h5py only. Left:

- **Check the XDMF output in ParaView by hand.** The output was checked
  with VTK's XDMF2 reader only (3D grids and vector proxies are right; 2D
  grids land in VTK's y–z plane). Open `advection.xmf` (from
  `examples/advection.cpp`) and `heat.xmf` (from `examples/checkpoint.py`)
  in ParaView, and add a screenshot to
  `docs/user-guide/checkpointing.rst`. Done when: the screenshot is in the
  docs, and any problem it shows is fixed.
- **Datasets without the repeated periodic plane.** Datasets have N+1
  entries along every axis the stratum does not extend along; on a periodic
  axis the last plane repeats plane 0, which readers outside DecLib++ must
  drop (`declib.post` does). Write datasets of the true extent (N along
  periodic axes) with a writer that selects the owned entries through HDF5
  hyperslabs instead of the DMDA `VecView`, bump `declib_format_version` and
  keep reading version 1, in C++ and in `declib.post`. Done when: new files
  have no repeated plane and old files still load.

## Composed operators, multi-form spaces and solvers

`ComposedOperator` (any combination of linear, bilinear and nonlinear
operators, with exact and approximate Jacobians), `MultiFormSpace`,
`MultiForm` and `MultiOperator` (mixed spaces and block operators on
`MATNEST`), `LinearProblem`/`LinearSolver` on `KSP` (with an identity or
diagonal left-hand side for explicit time stepping) and
`NonlinearProblem`/`NonlinearSolver` on `SNES` follow the plan in
`TODO-operators-solvers.md`, together with public pointwise algebra and
special functions on forms, and a capability contract (action, adjoint
action, assembly, adjoint assembly, Jacobian and Jacobian adjoint, each
assembled and matrix-free) for every operator. Chris confirmed the plan's
decisions on 2026-12-04. The groundwork and the capability contract (item 1 of
its order of work), the pointwise algebra (item 2), `Expr` with
`ComposedOperator` (item 3) and `MultiFormSpace`, `MultiForm`,
`MultiOperator` with multi-output composed operators and block Jacobians
(item 4), `LinearProblem`/`LinearSolver` (item 5) and
`NonlinearProblem`/`NonlinearSolver` (item 6) are done; the plan is complete.

Linear solver follow-ups: `LinearSolver::solve_transpose` with essential
conditions and (transpose) null spaces; refill the eliminated matrix in
place (`assemble_into` plus elimination) when the operator of a problem with
essential conditions changes, instead of assembling a new one; nested field
splits for systems of more than two components.

Nonlinear solver follow-ups: a Schur complement preconditioner for
nonlinear block systems (built from the Jacobian at the iterate); refill
the Jacobian matrices in place when only the coefficients change; a
preconditioner operator that follows the Newton iterate.

Pointwise follow-ups: fuse chains of pointwise operations into one kernel
(`ComposedOperator` now sees the chains), and cache the cell measures per
space instead of recomputing them for every `PointwiseMap`.

Composed-operator follow-ups: keep the symbolic phase of the
products in assembled composed Jacobians (`MatProduct` reuse, plan C.3);
evaluate independent branches of a graph without a temporary per node
(each inner node owns one form now); in approximate Jacobians, make a
block null when the approximation drops every path from its argument to
its output (now it is present and acts as zero).

Multi-form follow-up: implicit conversion of a `FormSpace` to a
one-component `MultiFormSpace` (plan D.1).

Done when: every item of that plan is merged with its tests and docs, and
the plan file is deleted.

## Open questions for Chris

- **`weno_epsilon` default.** It is 1 now. Changing it to 0.1 reduces the
  WENO5 overshoot at a step from about 1% to about 0.3%, but WENO3 then
  needs grids roughly twice as fine to reach third order.
