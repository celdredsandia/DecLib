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

Done when: WENO5 measures fifth order for every degree in
`declib_interior_convergence` on grids up to 128 cells (64 in 3D).

## Boundaries

- **`DualBoundary::Truncated`.** It is accepted but has no closure terms of
  its own: operators behave as with `Extended` and zero boundary data, and
  `set_boundary_values` and boundary spaces throw. Either implement the
  closure of the truncated dual complex (the dual exterior derivative
  without boundary cells) or remove the option. Done when: a test shows the
  truncated closure differs from zero natural data where it should, or the
  option is gone.
- **Boundary exterior derivative.** Boundary form spaces have Hodge stars,
  pairings and inner products, but no exterior derivative of their own.
  Done when: `d` on a `BoundaryFormSpace` satisfies d∘d = 0 and commutes
  with `Trace`.
- **Essential conditions from a boundary form.** `EssentialCondition` takes
  a function; it could also take a form of the boundary space. Done when:
  `with_essential` accepts a boundary form and `apply_essential` imposes it.

## Checkpointing and plotting output

`CheckpointFile` saves meshes and forms (single values and time series) to
HDF5, `ProxyReconstruction` gives point values of k-forms, and
`write_xdmf` describes the output for ParaView and VisIt. Two things are
left:

- **Check the XDMF output in ParaView by hand.** The output was checked
  with VTK's XDMF2 reader only (3D grids and vector proxies are right; 2D
  grids land in VTK's y–z plane). Open `advection.xmf` (from
  `examples/advection.cpp`) and `heat.xmf` (from `examples/checkpoint.py`)
  in ParaView, and add a screenshot to
  `docs/user-guide/checkpointing.rst`. Done when: the screenshot is in the
  docs, and any problem it shows is fixed.
- **Datasets without the repeated periodic plane, and post-processing
  tools.** Datasets have N+1 entries along every axis the stratum does not
  extend along; on a periodic axis the last plane repeats plane 0, which
  readers outside DecLib++ must drop. Write datasets of the true extent (N
  along periodic axes) with a writer that selects the owned entries through
  HDF5 hyperslabs instead of the DMDA `VecView`, bump
  `declib_format_version` and keep reading version 1. Add a Python
  post-processing package (`declib.post`) that opens a file with h5py only
  (no MPI or PETSc), returns each form as NumPy arrays per stratum with
  coordinates, reconstructs proxies offline, and plots slices and time
  series with matplotlib. Done when: new files have no repeated plane, old
  files still load, and `declib.post` reads and plots the example outputs,
  with tests and a user-guide section.
  The plotting and analysis helpers (loader, 1D/2D/3D plots, animations,
  mesh plots) are planned in `TODO-plotting-analysis.py`.

## Open questions for Chris

- **`weno_epsilon` default.** It is 1 now. Changing it to 0.1 reduces the
  WENO5 overshoot at a step from about 1% to about 0.3%, but WENO3 then
  needs grids roughly twice as fine to reach third order.
