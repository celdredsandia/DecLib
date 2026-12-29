# TODO

Remaining work on DecLib++, grouped by category and, within each category,
by urgency. What the library already does is in the user guide (summed up
in `README.md`); how each piece was built and measured is in the plans under
`plans/` and the studies under `tools/studies/`.

## How to read and update this file

Every item carries one of two tags:

- **New**: unlocks something the library cannot do today (a new scheme,
  operator, backend, input or output).
- **Fix**: makes an existing capability more correct, more accurate,
  faster or cleaner, or checks a choice it already makes.

Urgency, within each category:

- **Now**: under way or next on an agreed plan, or the library gives a
  wrong or inconsistent result today.
- **Next**: limits common use today, has a workaround, and is worth the
  next round of work.
- **Later**: rarely used paths, edge cases with a workaround, performance
  off the critical path, choices to confirm, and research questions.

Each item says what is missing and, where there is a clear test, when it
is done. When you finish, start or discover an item, update this file in
the same pull request, and document finished capabilities in the user
guide (see `AGENTS.md`). Put a new item in its category under the
urgency that fits, with its tag.

Interfaces that are declared but not implemented throw when they are
built: `HodgeScheme::HighOrder` with a material, on `BoundaryHodgeStar`
(except `Sbp`) or on mapped geometries (except `Sbp` on orthogonal maps),
full tensor materials on the diagonal star unless they are diagonal along
the grid lines, materials on boundary Hodge stars, the diagonal star on
non-orthogonal mapped geometries, `CovariantExteriorDerivative` with a
connection whose transport is not the identity, and `Backend::Plex` spaces.

## Contents and the most urgent items

| Category | Now | Next | Later | New | Fix |
|---|---|---|---|---|---|
| [1. Code generation](#1-code-generation) |  | 4 | 5 | 4 | 5 |
| [2. Performance](#2-performance) |  | 4 | 13 |  | 17 |
| [3. Hodge stars](#3-hodge-stars) |  | 7 | 16 | 10 | 13 |
| [4. Boundary conditions](#4-boundary-conditions) |  | 1 | 1 | 1 | 1 |
| [5. Transport](#5-transport-interior-product-lie-derivative-reconstructions) | 1 | 8 | 18 | 12 | 15 |
| [6. TRiSK and wedge products](#6-trisk-operators-and-wedge-products) |  | 8 | 8 | 4 | 12 |
| [7. Differentiability](#7-differentiability) |  | 5 | 5 | 2 | 8 |
| [8. Geometry, meshes and backends](#8-geometry-meshes-and-backends) |  | 1 | 6 | 4 | 3 |
| [9. Operators, solvers and graphs](#9-operators-solvers-and-graphs) |  | 1 | 9 | 5 | 5 |
| [10. Output](#10-output-checkpoints-and-plots) |  | 2 |  |  | 2 |

The items marked Now, across the whole file:

- **New**: local bounds-preserving limiting, the steps after the first:
  [5](#5-transport-interior-product-lie-derivative-reconstructions).

---

## 1. Code generation

The stencil representation and kernel compiler (`src/ir/`,
`docs/developer/stencil-representation.rst`) are finished
(`plans/TODO-stencil-dsl.md`, which records what each step built, measured
and left): operators are written as statements, from which their action,
transposes, derivatives and matrices are generated, alone and fused in
graphs. Three tests keep it so (label `lint`, and the contract checks of
`tests/operator_contract.hpp`): no hand-written loops outside
`cmake/host-loop-allowlist.txt`, a contract test for every public operator,
and a generated kernel behind every operator but the solves and the
boundary stars with several entries per row. The items below are what the audit found left.

### Next

- **Fix: large and slow kernels.** `plans/TODO-kernel-size-and-speed.md`:
  the kernels fold their constants, vectorize, write a repeated formula
  once and share their divisions, and derivatives and transposes keep the
  partials of each face while the state stays the same. Transposes with
  boundary data in 3D still take ten times those without.
- **New: point functions on devices.** C++ functions called in statements
  (`PointFunction`) run on the host only, which keeps GEMINA-DEC's cell and
  face kernels off GPUs.

- **Fix: operators that do not fuse in compiled graphs.** They run
  generated kernels of their own, one after the other
  (`ComposedOperator::explain()` names them and why); each costs a pass
  over the grid and a ghost exchange:
  - transposes of operators that write natural boundary data: the cup
    products, `TriskQ` and its derivatives at walls, and
    `natural_data_transpose()` where two walls meet;
  - derivatives that read beyond the ghost layers: the kinetic energies and
    `MassFlux` with the Hollingsworth average, the derivatives of
    `TriskQ` and `MassFluxRatio` with WENO weights at walls, and the
    transposes in the skew form and the adjoint fiber term where the grid
    has fewer ghost layers than twice the extrusion's reach;
  - `MassFlux` and the kinetic energies with a star that is solved
    (inverse Galerkin), the tangent of a mass-flux ratio with frozen
    weights, and derivatives that hold a sum over the grid;
  - the collocation stars in 3D with walls on the host, where the chain of
    kernels runs 1.2 to 2.6 times slower than the matrices (the default
    there, `-declib_chains`): their wall rows must get faster first;
  - `LieDerivative` as a node, on grids with walls, with a reference state
    or with the velocity of a density: its own graph runs compiled, but is
    not inlined in the graph around it;
  - `VelocityGradient` on curved 3D grids with walls, a matrix with rows of
    hundreds of weights: a kernel of that length takes minutes to compile;
  - the derivatives of a maximum or minimum in the form it reads, of a node
    whose scaled form its scalar also reads, and the values of composed
    functionals (scalars, not forms).
- **Fix: a step that reads data starts a new kernel.** A value with
  natural data beyond the walls is not inlined into the steps that read it, so
  GEMINA-DEC's curl form runs one kernel on periodic grids and seven with
  walls, 1.2 against 11 to 18 ms on 256 x 256 cells. Inlining the outside
  statements next to the owned ones would fuse them. Done when the curl form
  with walls takes at most three times the periodic one.

### Later

- **Fix: the operator kernels still written by hand**
  (`cmake/host-loop-allowlist.txt`, category `kernel`): block, directional
  and sector stencils next to walls and cut cells (a statement per class of
  a face times every cell of its block is too large to generate; tables of
  weights per class would do), the closures of dual-hosted forms at walls,
  the opt-in matrix-free Galerkin mass matrix, the penalties and inflow
  data of `SkewLieDerivative`, and the derivatives of the TRiSK closures
  applied on their own. `plans/TODO-remaining-stencil-pieces.md` says how each
  of them goes.
- **New: data parts in the user stencil language.** `StencilOperator` reads
  natural boundary data, exterior values, tables and sums over the grid; it
  cannot write natural data yet (the internal statements can).
- **New: MLIR and XLA.** The xDSL `stencil` dialect as an exchange format
  or backend, LAPIS as an emitter of Kokkos source, a JAX export as an
  independent oracle for derivatives. Left out of the plan by Chris; its
  sections C and I.3 keep the assessment.
- **New: time steppers in expression graphs.** A stage or a whole step as
  one composed operator, so stages fuse and tile in time. Time integration
  lives in user libraries today. Left out of the plan by Chris.
- **Fix: measurements to repeat after step 6's schedule.** Before the cost
  model, the compiled evaluation of `⋆⁻¹d⋆d u + u³ + eᵘu` cost about twice
  its compiled tangent, and the WENO5 mass-flux ratio and the derivatives
  of reduction-scaled graphs were slower compiled than node by node
  (`tools/studies/stencil-dsl/results-step5e-n6.txt`). The mass-flux ratio
  adjoint is still slower compiled (2.6 ms) than the node's own (1.4 ms):
  its six stored partials per face cost more than they save.

## 2. Performance

### Next

- **Fix: GPU verification.** Everything runs through Kokkos and
  `VECKOKKOS`/`MATAIJKOKKOS` but has been tested on the OpenMP and Serial
  backends only. Build PETSc with a CUDA or HIP Kokkos backend, run the full
  CTest suite (C++ on 1, 2 and 4 ranks, pytest, examples), fix the
  host/device assumptions it exposes, and fill in the table of tested
  backends and timings that `docs/user-guide/performance-portability.rst`
  leaves as a `todo`. Done when: the full suite passes on a GPU backend
  and the docs list the tested backends with timings.
- **Fix: precomputed device metric data.** Measures, de Rham maps and the
  Galerkin, discrete geometric and metric-averaged stars are computed on
  the host from batched map calls, and the CG nodes of
  `PolynomialGeometry` are replicated on every rank. Distributed, ghosted
  metric data on the device would move the assembly to Kokkos kernels and
  bound the memory per rank. The MGD metric factors are host callbacks
  evaluated serially too (they dominate the matrix-free build).
- **Fix: the Lie derivative outside the reconstruction.** One application
  costs nearly the same with every pencil rule (upwind 0.86 to 0.94 of
  WENO5, `tools/studies/extrusion-reconstructions/FINDINGS.md` section
  9.1), so most of it is the velocity averaging, the face loops and the
  exterior derivative: profile and speed up that part. The expensive
  options: velocity order 6 (3 to 11 times WENO5), BVD (2.3 to 2.5) and the
  block stencils (multi-resolution 23 times in 3D, directional and sector
  14 to 15 times in 2D).
- **Fix: transport on mapped grids without a generated kernel.** Where the
  extrusion is not lowered ([1](#1-code-generation)), one application of
  `LieDerivative` with WENO5 takes 9 to 14 times as long as on a box (2D,
  64² cells, one core): vector velocities, open or closed walls, and WENO on
  a `PolynomialGeometry`, whose smoothness indicators read a table of
  physical measures. A flux on a periodic analytic map is lowered since pull
  request #221 and costs what the box costs, as do densities with the
  geometric carrier. The general kernel
  (`InteriorKernel::apply()`) spends about half of its time setting its
  per-face scratch to zero: `IxPlan` and `IxTerms` have room for 14 velocity
  samples, and velocity order 2 uses one. With room for 5 it runs 2.0 to 2.3
  times faster. Two steps, the small one first: size or clear the scratch by the samples in
  use; lower the three cases. Done when: WENO5 costs at most twice the
  box on every mapped grid of `kform_study cost` (GEMINA-DEC,
  `reports/advection/code`).

### Later

- **Fix: the `Sbp` star's fused sweep.** It applies its tensor product over
  the full stencil (9³ source cells per 3D cell at order 6, up to 15³ near
  `UniformDual` corners; Pam 5³): 4 to 5 times slower to apply and 9 to 20
  times slower to assemble than Pam on 24³ cells. One 1D sweep per axis
  would cut both.
- **Fix: collocation star assembly and solves.** The Chebyshev terms of the
  forward star (12 to 34 per dual axis, one `MatMult` and one ghost
  exchange each) as sweeps along grid lines, several terms per exchange,
  with the pencil swaps of the distributed MGD tensor solves on distributed
  axes; the host assembly loops (0.4 to 1.9 s in 3D at 24 cells).
- **Fix: preconditioners for mass inverses on maps.** The MGD Mass inverse
  and the dual-sourced collocation stars solve with CG and Jacobi (0.3 s
  per application for 1-forms at order 4 on a curved 16³ grid; about 20
  iterations on the wavy map); the tensor-product `M` of the reference
  grid would be a better preconditioner.
- **Fix: MGD matrix-free and order-6 costs.** The matrix-free apply costs 5
  to 7 times the assembled product on CPUs (order 6, 3D); the assembled
  order-6 3D build is bound by the memory traffic of its dense rows (about
  3 300 nonzeros per row for 1-forms).
- **Fix: matrix-free transpose of the sparse high-order star.** It uses the
  assembled matrix (`LinearOperator`'s default).
- **Fix: derivatives of the TRiSK operators at walls.** Applied one at a
  time they take 1.5 times, and transposed 4.4 times, as long as the stored
  matrices they replaced (medians in 2D; on 128 x 128 cells the transpose of
  `TriskQ` in the flux takes 1.8 ms instead of 0.2). `assemble()` is cheap
  now, so a linear operator could keep its matrix after a few applications at
  a fixed state.
- **Fix: transposed WENO derivatives near walls.** In 3D with cut cells
  the kernel takes 73 s to compile the first time, and 450 ms on 32^3
  cells (23 ms on the periodic grid): every point near a wall evaluates the
  reverse sweeps of all wall classes at once. Loops per wall class would fix
  both.
- **Fix: assembling fixed-weight bilinear transposes.**
  `transpose_left(B)->fix_right(w)` assembles by coloring (several dozen
  applications for a wedge); wedges could assemble it from their stencils.
- **Fix: colored assembly of adjoint-graph Jacobians.** 10 to 700
  evaluations; the nodes' local second derivatives could be used directly
  where a time loop needs them.
- **Fix: less metric memory on orthogonal maps.** The interior product
  tables hold `n²` entries of `J⁻¹` per point; storing `h_a` and `R` (only
  `h_a` on separable maps) needs a kernel layout per geometry kind.
- **Fix: one kernel pass for ratio references.** Their composition costs
  2.0 times the plain apply; a fused path needs the carrier's face value in
  the kernel without the mixing ratio's local ratio clip.
- **Fix: Anderson work vectors.** Two per difference kept, plus five, are
  allocated at every solve; a solver that runs once per time step would
  keep them.
- **Fix: shared factorizations in `EigenSolver`.** It refactors `A - σB`
  when the target or an operator changes, and the primal route refactors at
  each of its (at most `max_attempts`) solves, since every `EPS` builds its
  own `ST`.

## 3. Hodge stars

Rectilinear: the diagonal star, `HighOrder` (orders 4 and 6, `Pam`, `Full`,
`Sbp`), Galerkin (Whitney and MGD orders 4 and 6), discrete geometric,
metric-averaged and collocation stars. Mapped: all but `Pam` and `Full`
(`Sbp` on orthogonal maps only). The finished plans
`plans/TODO-mgd-hodge-star.md`, `plans/TODO-cross-paired-collocation-star.md`
and `plans/TODO-dual-collocation-star.md` record Chris's decisions.

### Next

- **New: materials on boundary Hodge stars.** `BoundaryHodgeStar` takes no
  `Material` for any scheme. It needs the diamond average on the
  codimension-1 boundary diamonds (a primal boundary cell times its
  boundary dual cell), so weighted natural data convert as now; on
  orthogonal maps the diagonal boundary star would average over the
  boundary diamonds like the domain star. Done when:
  `BoundaryHodgeStar::create` takes a `Material`, with the boundary
  analogues of the identities in `test_material.cpp`.
- **New: `HodgeScheme::HighOrder` with a `Material`.** The diamond weights
  do not commute with the stencil; a symmetric `W^{1/2} S W^{1/2}` form is
  the likely answer. `Sbp` has no material version either (the collocation
  star covers scalar and tensor materials).
- **New: the factors of a star's mass matrix.** The Galerkin and other
  quadrature-based stars could give out the `R` and `Q` of `M = Rᵀ Q R`: the
  map from cochains to field values at the quadrature points, and the
  weights there. GEMINA-DEC's `dissipative-em` bracket needs them to put its
  forces and the temperature at the points, the only way found to keep
  symmetry, degeneracy and Ohm's law with a non-diagonal star
  (`plans/maxwell-study.md` there, section E.2). Done when: `R` and `Q` are
  operators usable in expression graphs, with a test that `Rᵀ Q R` is the
  star's mass matrix to round-off.
- **Fix: the `Sbp` 1-form Hodge Laplacian with wall data.** With nonzero
  essential or natural data on the walls it converges at 2 (1.9 to 2.4) at
  order 4 and 3 at order 6 (`SbpAccuracy.OneFormHodgeLaplacian`); 0-form
  problems reach 3 and 4, fields with vanishing wall terms 3 at both. Not
  understood. The collocation study sees the same on maps with cross terms:
  a layer of a few cells at the walls with the amplitude of the wall rows
  (`tools/studies/cross-paired-collocation/FINDINGS.md`, section 6.6).
- **Fix: `Sbp` data on dual-hosted spaces.** These are norm-weighted
  values, but `NaturalCondition::value` and `set_natural_values` apply the
  de Rham map, so dual-hosted `Sbp` Dirichlet data must go through
  `Form::set_boundary_values(region, omega, kind, options)` before the
  solve. Reading the space's scheme there needs the space to know its
  stars.
- **Fix: collocation natural data on box edges and corners.** The edge and
  corner values that the forward star writes and the pairing reads are not
  seen by `Form::boundary_values()` or the boundary space, and only
  `set_boundary_values(region, omega, kind, options)` fills them; the other
  overloads, `NaturalCondition::value` and `set_natural_values` derive them
  from the faces (rate 2.2 to 2.5 instead of 3 at order 6). The nested
  codifferential `⋆⁻¹ d~ ⋆` of primal-hosted forms differs from
  `M⁻¹ dᵀ M` by a boundary term in that data; `codifferential()` uses the
  latter, and `codifferential()` and `hodge_laplacian()` drop the data in
  their intermediate forms, while user compositions such as `d~ ⋆` read
  them, which `apply_transpose()` and `assemble()` do not track.
- **Fix: `star_reduction` on mapped geometries.** It runs only for `Sbp` on
  an orthogonal map; the other schemes would work on any map but are not
  enabled there.

### Later

- **New: an energy-conserving high-order closure for the dual-side
  collocation star with walls.** Research. A scheme that mixes the two
  sides and relies on the adjointness of `d` and `d~` through the full
  pairing (Maxwell with `H` primal and `E` dual) is not energy-conserving
  with walls at orders 4 and 6 (complex eigenvalues, rates 2.1 to 2.9);
  periodic grids and order 2 are exact; zero wall weights fix the energy
  but make the eigenvalues first order (FINDINGS.md section 7.6). Known
  limit, built and documented on Chris's decision (2026-12-16).
- **New: a high-order collocation Maxwell cavity.**
  `examples/collocation_maxwell.cpp` runs periodic at high order and its
  cavity at order 2; waits for the closure above.
- **New: cross-paired boundary stars.** MGD (`P_F^{-T} M_F` per face) and
  collocation (`S~^{-1} T G` along the face) need values on the box edges
  and corners, which boundary spaces do not hold; both give the mass form
  now (Chris, 2026-12-11, for collocation: mass form only until boundary
  spaces carry edge data).
- **New: MGD order 8 (degree 7).** Likely too expensive for use; the tables
  and kernels take `p` up to 5.
- **New: `HodgeScheme::HighOrder` for `SkewLieDerivative`**, which needs a
  diagonal star.
- **New: an `is_symmetric()` query on operators.** The inverse directions
  of the Galerkin, discrete geometric and metric-averaged stars use CG on
  their matrices directly.
- **New: full tensor materials beyond cell averages.** Piecewise-constant
  tensors average the matrices over a region, not their harmonic or layered
  combinations, and `CoefficientAverage` does not apply to them.
- **Fix: symmetric high-order closures at walls.** Research
  (`tools/studies/sbp-wall-closures/`). The closures reach second order at
  walls (4/2, 6/2) and third-order Poisson only on the shifted layouts;
  the wall vertex cell stays decoupled (first-order row, Neumann Poisson
  second order); 6/3 was not reached with up to 12 moved vertices (`Sbp`
  reaches 0-form Poisson of order 4 at order 6 with norm-weighted dual
  cochains); on the uniform layouts symmetric blocks cannot be pointwise
  accurate to half the interior order (moment obstruction), so they keep
  the symmetric truncation.
- **Fix: discrete geometric star in 3D.** The face-type construction passes
  the patch test only on planar faces; a global solve for the virtual face
  points may close the gap. Dual faces cut at a wall are not corrected and
  cut dual cells use only domain dofs, so the dual-sourced stars are first
  order in the max norm there. Its boundary 1-form star in 3D uses the
  chord plane of each face cell (second order on curved faces).
- **Fix: a rigorous positivity check for the metric-averaged star.** Scaled
  diagonal dominance fails on moderately skewed 3D grids (row sum 1.24 on
  the perturbed test map), where it rests on a Lanczos estimate (0.48), not
  a proof. A local criterion that sees the whole compound metric at a point
  would make it rigorous and cheaper. Its cross terms use reference boxes,
  `O(h²)` off with barycentric dual vertices.
- **Fix: Galerkin star with barycentric dual vertices.** The dual-sourced
  direction integrates over the images of the reference dual boxes, not
  the barycentric dual cells (`O(h²)`).
- **Fix: order-2 stars at walls.** The Galerkin stars that involve dual
  cells cut at a wall are first order in the max norm there, like the
  diagonal star (reading natural data was measured and not taken, Chris,
  2026-12-08); the rows of the order-2 cross-paired star next to walls stay
  first order (the Whitney cross pairing's wall rows).
- **Fix: the MGD proxy next to walls.** Order `p` for forms of degree 1 and
  up, `p + 1` for 0-forms.
- **Fix: essential data in the nested cross-paired form.** Primal-hosted
  problems are first order; the documented route is the block form
  multiplied by `Pᵀ` (the Mass finite element system).
- **Fix: `UniformDual` at order 6** needs 19 cells per bounded axis and is
  pre-asymptotic below about 50 in 1D.
- **Fix: `Pam` and `Full` on mapped geometries.** They throw: with a varying
  metric weight their symmetric versions are second order (study of
  2026-12-09). `Sbp` on non-orthogonal maps throws too (its off-diagonal
  metric needs a positivity check, `docs/theory/hodge-star-constructions.md`).
  The collocation star covers both cases; lifting these is optional.

## 4. Boundary conditions

### Next

- **New: natural conditions on dual-hosted forms.** `NaturalCondition`
  gives tr ⋆u and tr ⋆du for primal-hosted forms and tr u and tr δu for
  dual-hosted ones. Prescribing tr ⋆u or tr ⋆du of a dual-hosted form
  means constraining the boundary dofs of ⋆u inside the codifferential
  (`with_natural` throws; solvers solve for v = ⋆u instead). Done when:
  `with_natural` accepts `star_value` and `star_derivative_value` on
  dual-hosted spaces, with the tests of `test_natural_conditions.cpp`
  extended to them.

### Later

- **Fix: δu data on the dual complex.** The diagonal star on the half
  cells limits them to L2 order 3/2 (max order 1); a boundary-corrected
  star would restore order 2.

## 5. Transport: interior product, Lie derivative, reconstructions

The finished plans `plans/TODO-extrusion-reconstructions.md` and
`plans/TODO-well-balanced-weno.md` record the reconstructions and
references; the user guide's "Choosing a reconstruction" and "Choosing a
reference" give the recommendations. Done when, for the accuracy items:
WENO5 measures fifth order for every degree in
`declib_interior_convergence` on grids up to 128 cells (64 in 3D).

### Now

- **New: local bounds-preserving limiting.** Plan pull request #210
  (`plans/TODO-local-bounds-limiting.md`, decided on 2026-12-23; its steps
  run on Chris's go). In: local bounds of plain densities
  (`MixingRatio::volume()`), wider neighbourhoods (`RatioNeighbourhood`),
  bounds that keep smooth extrema (`RatioBounds::SmoothExtrema`), the local
  bounds of 0-forms (`FaceBound::Monotone` and `SmoothExtrema`), and
  `FluxLimiter` (Zalesak) for a density moved by given face fluxes
  inside a time step, with `FaceValue` and `NeighbourExtremum`, and
  `LimitedFlux`, the differentiable blend of two fluxes of a density, plain or
  carried by another (tracers, and the volume in flows that compress), and
  `FluxLimiter::limit()`, which counts sources in the cells with the fluxes, with `DonorCellFlux` for steps
  beyond the full CFL number.
  `LieOptions::flux_limiter` puts it into the Lie derivative of a density. Cells cut by
  walls have all of it, open walls included (`WallFlux`, `RatioLimitedFlux`), and
  `EdgeBoundOptions` limits the thickness of `MassFluxRatio` and the potential
  vorticity of `TriskQ`.
  The bounds default to a cell and its face neighbours; "Choosing a limiter" in the user guide
  and the theory page on bound-preserving limiting compare the limiters.
  Left, the gaps: open walls on mapped grids, the flux limiter with a reference state,
  inflow data in the bounds of `LimitedFlux` on whole cells at walls,
  `InteriorProduct` alone with a mixing ratio on cut cells, and the limited
  outflow trace of 0-forms on mapped grids. Every operator is written in the stencil representation
  and differentiable (Chris, 2026-12-23).

### Next

- **Fix: full WENO order for every degree.** The Lie derivative of a
  top-degree form, d i_X α, converges more slowly than i_X α on coarse
  grids, because it differences the WENO error (try another splitting).
  The fiber term on tangent and cotangent bundles (`VelocityGradient` at
  the cell centre times the cochain value) is second order, which caps
  WENO there for non-affine velocities; a fourth-order cell average of G T
  is left.
- **Fix: inflow and outflow closures.** On dual-hosted forms the cut
  boundary cells are closed by boundary fluxes and are first order relative
  to the values of k-forms, k ≥ 1 (one-sided stencils on the cut cells
  would keep the order). At outflow faces WENO3 falls back to second-order
  extrapolation and WENO5 to its third-order substencil (GEMINA-DEC's
  `advection-inflow-2d`: L2 order 3.4, L∞ 3 with WENO5 from 64 to 128
  cells).
- **Fix: upwind and WENO5 next to walls on irregular layouts.** On uniform
  dual cells and the shifted-both layout, upwind's Lie derivative of
  primal-hosted k-forms, k ≥ 1, keeps a bounded, non-shrinking error next
  to the walls (piecewise constant density on the irregular primal cells),
  and WENO5 of dual-hosted 0-forms is second order there; a higher-order
  trace or upwind cell value would lift both.
- **Fix: uniform states on irregular vertex grids.** Reference densities of
  ρ = 1 jump with the jitter, and every upwind-biased reconstruction loses
  the uniform state by O(1) (0.5 to 2.3 after one swirl period on a
  quarter-cell jittered grid; centered within 1%; study section 7.4). A
  free-stream preserving variant would reconstruct physical densities and
  multiply by the physical flux cochain, with its own frozen linearization.
- **Fix: flux velocities on curved maps.** The reference velocity divides
  each face flux by `det J` at the face centre, which caps velocity orders
  4 and 6 at second order (vector velocities keep them); deconvolve the
  reference flux density first.
- **New: `SkewLieDerivative` for k-forms, k ≥ 1, on non-periodic grids.**
  Only primal-hosted 0-forms are supported. Constant extrapolation keeps
  the summation-by-parts identity but is zeroth order locally, and linear
  extrapolation makes the boundary form indefinite; needs a
  boundary-modified energy norm or boundary-adapted centered stencils.
- **New: block stencils with cut cells and irregular layouts.** `Block` and
  `Directional` throw `TypeError` for dual-hosted forms on grids with walls
  and on irregular layouts.
- **New: cut-cell variants of the Lie derivative options.** The adjoint
  fiber term on dual-hosted forms of an open grid, and with velocity
  interpolation of order 4 or 6 there; the fourth-order face density and
  the advected density for densities hosted on the dual complex of an open
  grid. Local bounds there (`MixingRatio`, `LieOptions::flux_limiter`) with open walls on
  mapped grids, whose `WallFlux` is rectilinear, and with a reference state.

### Later

- **New: well-balanced references in more places.** Limiters with a
  reference on degrees below `n` and on forms with cut cells; supplied
  faces, the geometric carrier and Lie derivatives with a reference on cut
  cells or with the adjoint fiber term.
- **New: partially dry cells.** A shore inside a cell: the face rule keeps
  positivity and the lake at rest, not the sub-cell shoreline (the study's
  wet/dry momentum switch lives in its driver).
- **New: moving equilibria.** Moving water and geostrophic balance, which
  involve the kinetic energy and PV operators, and references for the TRiSK
  operators (WENO `Q`, a reconstructed mass flux).
- **New: a sharp and nearly bounded block rule.** Block stencils overshoot
  15 to 17% of the jump at corners in the 2D rotation and deformation
  (pencils 1 to 5%) with every candidate set and weight rule; the
  fixed-epsilon Z and TENO multi-resolution blocks are bounded but clip
  smooth extrema (L1 11 to 34% worse), and Barth-Jespersen blocks are
  bounded but second order and diffusive. Candidates: a hierarchical TENO
  test that does not fall back to `q_1` at extrema, or a limited quadratic
  block.
- **New: the local scale-invariant weights of Don, Li, Van Dao and Wang
  (2022)** (plan D.1): their local scale needs the paper; the obvious local
  analogue of the domain-mean epsilon would switch the weights off at
  discontinuities.
- **Fix: the sixth-order product in more places.** On block stencils (from
  the level-2 degree-4 polynomial), near walls and irregular cells (it
  falls back to fourth order), and with face bounds (off: clipping its
  terms near vacuum broke the mixing-ratio cell bounds; a bound-preserving
  way to limit terms two cells away is open).
- **New: the volume form as a carrier with a reference state.**
  `MixingRatio::volume()` with a `ReferenceState` throws: local bounds of a
  total density whose deviation is reconstructed (a lake at rest over
  topography). Done when: it keeps the bounds and the rest state, with the
  derivatives of the active branch.
- **New: a wider neighbourhood for the bounds of 0-forms.** The bound of
  `FaceBound::Monotone` works axis by axis and admits only the upwind
  neighbour of each, which costs a third of the L1 error of WENO5 on shapes
  in 2D. A limiter of the whole of `i_X df` at a vertex could use the range
  of all its neighbours, as `RatioNeighbourhood` does for densities. Done
  when: it is measured against `SmoothExtrema`.
- **Fix: bounded 0-forms on the dual complex next to an outflow wall of a
  mapped grid.** Where the normal velocity changes sign between the wall and
  the first vertex inside, the edge cut by the wall is upwind and its value on
  the wall is extrapolated from inside. On rectilinear grids that value is
  limited; on mapped grids `f` can leave its range there. Done when:
  `limited_outflow_traces()` reads the reference grid's layout.
- **Fix: the upwind reconstruction above velocity order 2 with a limiter.**
  No limiter runs for it and its fourth-order product correction is not
  clipped, so `FaceBound` and `MixingRatio` do not bound it there (they do
  at order 2). Done when: the correction is clipped, or the combination
  throws.
- **Fix: ratio references and their bounds.** A ratio reference with
  infinite bounds is not limited (unlike a plain mixing ratio); local ratio
  bounds see one neighbour at a wall, so a monotone reference ratio counts
  as an extremum next to it.
- **Fix: well-balanced gaps on blocks and near walls.** The block stencils'
  multi-resolution weights are not scale invariant, so only the reference
  itself, not its ratio family, is exact on blocks; centered references of
  order 4 and 6 run on pencils only and drop to the average of two cells
  within one or two cells of a wall.
- **Fix: the well-balanced study.** The geometric carrier on block stencils
  is not measured, a moving Euler test is missing, and the runs predate the
  `EpsilonScale::Auto` and Z-weight defaults.
- **Fix: the velocity gradient at walls.** One-sided differences of the
  proxy converge at 1.5 to 1.7 on the annulus (1.8 on an identity-mapped
  box), second order inside.
- **Fix: choices to confirm against the papers.** BVD: the cell-wise
  boundary variation of Sun, Inaba and Xiao (2016) with one THINC steepness
  (no multi-stage selection of Deng et al. 2018), only where cells -3..3 are
  uniform and inside the domain, and throwing after WENO7 and TENO8.
  Limiters next to walls: the one-sided TVD slope; MP5 and PPM fall back to
  WENO5 where their five cells are not all usable, skipping the MP clip;
  PPM's C = 1.25. CWENO-Z's gamma_Hi = 0.75 with parabolas 1:2:1; TENO8's
  tau_8 taken as tau_6; TENO6 and TENO8 cutoffs 1e-7 and 1e-8 (only TENO5's
  1e-5 and TENO-A's constants checked).
- **Fix: TENO8's WENO7 fallback at walls.** Rates on coarse open boxes are
  erratic (3D k = 3: 6.9 then 1.0) and pre-asymptotic on finer grids
  (FINDINGS.md section 4.4).
- **Fix: TENO-A with a fixed epsilon** takes the papers' unscaled xi², so
  it is scale invariant only with the domain-mean epsilon.
- **New: `FluxLimiter` and `FaceValue` in more places.** Multi-block grids;
  natural data on open faces (the ratio that flows in through a wall is
  taken from the cell inside); TENO and slope limiters in `FaceValue`; WENO
  next to cut cells, which falls back to the mean of the two cells; graphs
  of 3D WENO faces compile slowly.

## 6. TRiSK operators and wedge products

R, W, Phi, the kinetic energies (incl. Hollingsworth variants), `TriskQ`,
`MassFluxRatio`, the wall closure, open boundaries for both mappings and
the three cup products (straight, `AdjointCup`, `WhitneyCup`) exist
(`plans/TODO-trisk-cup-products.md`, finished).

### Next

- **New: second order for waves along `straight_on_primal` walls.** With
  `TriskHalfCellFlux` steady flows along a wall are second order, but the
  first rows of the edges along a wall keep a residual of about f dx / 4
  times the divergence of the half cells: a Kelvin wave has order 1.5 in the
  velocity, and a uniform potential vorticity changes there. An
  antisymmetric, PV compatible and consistent W does not exist on this
  stencil; a wider one is open.
- **Fix: `WhitneyCup` next to walls with `straight_on_primal`.** Rows are
  not consistent: the half dual cells count as whole cubes (`1 ∧ x` gives
  3/4 of a constant 2-form there, 9/16 in box corners). Merging the hats
  of extended vertices into their neighbours would fix the rows but likely
  lose the Leibniz rule; the TRiSK `Metric` R weighs half cells by measure.
- **Fix: `AdjointCup` next to walls with `straight_on_primal`.** Wall rows
  are first order (half cells, one-sided sums); the boundary data of the
  twisted argument could recover second order at the price of a boundary
  term in Frobenius. The plain variant throws on grids with walls.
- **Fix: the reconstructions in `TriskQ` and `MassFluxRatio`.** Both use
  their own Jiang-Shu WENO3/WENO5 in index space, not the framework of
  `src/stag/interior.*`: no WENO variants, epsilon scaling, TENO or slope
  limiters (they have bounds, `EdgeBoundOptions`), and on stretched or
  mapped grids the WENO value is not the higher-order face value.
- **New: Q^PE and Q^DBL.** The potential-enstrophy and doubly conserving
  coefficients, each with its own kinetic-energy cross weight (only the
  energy-conserving Q has a matched one).
- **New: reference comparisons in the shallow water example.** The coastal
  Kelvin wave in a channel, a steady geostrophic basin state, and a
  steepening wave comparing centred and upwinded depths (plan F.5); the
  example checks conserved quantities only.
- **Fix: stability of the cross weight 1/4 off uniform periodic grids.**
  It makes the energy-conserving `TriskQ` neutrally stable there; stretched
  and mapped grids and walls (where the cross average replaces a missing
  neighbour by the edge itself) are not measured.

- **Fix: nearly dry cells with rotation.** The bounds keep the thickness
  nonnegative, but `q = f/h` of a thin layer can accelerate the fluid until
  the admissible time step vanishes (a column on a layer of 1e-3; worst with
  the energy-conserving `TriskQ` on `straight_on_primal`). Candidates: a
  limit of `q` that depends on the thickness, friction in thin layers.

### Later

- **New: a composed operator for the whole shallow water system.**
  Tendencies are user code; `TriskQ::node` and `MassFluxRatio::node`
  already make user graphs differentiable and compiled.
- **New: higher-order absorbing conditions.** Flather-type conditions
  reflect obliquely incident waves (2e-3 to 6e-4 of a hump's energy at 20
  cells per unit length).
- **Fix: open boundaries not measured** on mapped grids (the weights are
  combinatorial and should carry over), the mass flux ratio on open edges
  (ĥ from inflow data), and the Hollingsworth cross average next to open
  edges.
- **Fix: `MassFluxRatio` next to walls.** The ratio is 1 on edges whose
  stencil reaches a wall-cut cell, which keeps Kelvin exact but leaves the
  depth centred; an extended cut-cell face density would upwind there.
- **Fix: `AdjointCup` next to walls with `twisted_on_primal`.** Rows on
  primal wall cells leave out terms that read the test form's extended
  cells (2D 1∧1: three quarters of the value). Kept with exact Frobenius
  (Chris, 2026-12-10): moving those terms made the rows consistent but
  broke the Leibniz rule.
- **Fix: APVM on non-orthogonal maps** adds only the two along-direction
  terms.
- **Fix: stars other than the diagonal one.** `TriskWallClosure` needs a
  star that keeps the wall flux zero when wall-crossing velocities are zero
  (a Galerkin star on a non-orthogonal map would need its own constraint);
  the HKRB cross average scales by the diagonal star's weights.
- **Fix: `PhiScheme::Custom`** takes terms of mapped velocities, not
  per-cell quadratic forms, and does not check the sum rule `Σ M_c = ⋆`.

## 7. Differentiability

`plans/TODO-differentiable-operators.md` (finished) records what is
differentiable. Solvers are not differentiated and a solve is not a graph
node: a model with a nested solve introduces an auxiliary variable and is
written as a larger coupled system (the plan's section I).

### Next

- **Fix: the derivatives that block stencils refuse next to walls**, where
  the hand-written kernel runs them: in the side of a smooth upwind switch,
  through an epsilon scaled by the domain mean, in the exterior values, of
  reference states in the vector field, and of a bounded ratio reference or
  a face bound with an offset reference.
- **Fix: data parts kept out of transport derivatives.** In the cut-cell
  interior derivative of k < n forms and the adjoint interior product, and
  in the lowering of linearizations to the frozen extrusion node.
- **Fix: `frozen_apply` coverage and its records.** Operators it does not
  lower to a differentiable node (anything but interior-product
  linearizations, `vector_field_jacobian()`, and compositions of them with
  operators that read no forms; and those with a reference state or exterior values in their
  coefficients) keep coefficients without a derivative. Its copy records
  live in a process-wide map keyed by the held form's address and are
  never removed (a leak in long runs).
- **Fix: `vector_field_jacobian()` gaps.** Not defined with a density or on
  cut cells; ignores the exterior values of its argument; with a smooth
  upwind switch it differs from `apply()` where |X| is below the switch
  width (a frozen-switch variant would make it homogeneous).
- **Fix: `TriskQ`'s velocity.** As a `BilinearOperator` of (q, F) it holds
  the velocity by reference, so composed operators leave its derivative out
  (`TriskQ::node` has it); the nodes read the owned values of the velocity,
  not its boundary values.

### Later

- **New: outputs in a `GlobalSpace`.** A node that packs scalar
  expressions into a form of numbers, for equations of scalar unknowns
  such as Lagrange multipliers; and checkpoints of global forms.
- **New: material coefficients as inputs of other stars.** Galerkin,
  discrete geometric, metric-averaged and high-order stars, full tensors on
  the diagonal star, and coefficients on a coarser mesh than the star's.
- **Fix: transposed solves on Kokkos matrices.** PETSc 3.26's transposed
  triangular solves of a refactored `MATSEQAIJKOKKOS` factorization corrupt
  memory, so `LinearSolver::solve_transpose` builds and factors the
  assembled transpose for Kokkos and nest types (twice the setup of an
  adjoint step). Use `KSPSolveTranspose` again once PETSc fixes it.
- **Fix: second derivatives of extrusions in the velocity with exterior
  values.** The derivative of an extrusion in the velocity is not
  differentiated again where the form has exterior values (inflow), so the
  Hessian of a density advected with its own density-weighted velocity
  across an open boundary is approximate (GEMINA-DEC's
  `advected-density-2d`).
- **Fix: Newton with TENO's sharp cutoff.** Its residual jumps where a
  stencil switches, so Picard, JFNK and `JacobianMode::Piecewise` all stall
  at the size of the jumps in an implicit step; the smooth cutoff is
  differentiable.

## 8. Geometry, meshes and backends

Rectilinear grids with every `AxisLayout`, and mapped geometries
(`AnalyticGeometry`, `PolynomialGeometry` of degree 1 to 5) are in.
Embedded surfaces, multi-block grids and the cubed sphere are out of scope
for now (Chris, curvilinear plan).

### Next

- **New: unstructured grids on DMPlex.** Nothing above the backend layer
  refers to `DMStag`; `docs/user-guide/unstructured-grids.rst` has the
  design: topology from the Hasse diagram with CSR incidence on device,
  simplicial or polyhedral geometry with circumcentric or barycentric
  duals, a `FormSpace` with a `PetscSection` on one depth stratum, kernels
  as sparse loops over the incidence, `BoundaryRegion::label`, and
  `CheckpointFile` for DMPlex meshes (it throws `TypeError` now). Materials
  need `Geometry::pair_average` on simplicial diamonds. No plan yet. Done
  when: the identity and convergence tests (d∘d = 0, Stokes, adjointness,
  Hodge Laplacian and Poisson convergence) pass on simplicial meshes.

### Later

- **New: non-trivial connections.** `TrivialConnection` and
  `CovariantExteriorDerivative` act componentwise in the global Cartesian
  frame. Once a frame can vary between cells (curved surfaces on DMPlex, or
  a non-Cartesian frame on purpose): a `Connection` with stored transport
  matrices (`TransportField`) and its curvature, and d∇ for non-identity
  transport. Done when: d∇ ∘ d∇ = 0 to round-off for flat non-trivial
  connections, and the curvature matches the continuum for non-flat ones.
- **New: high-order stars on non-orthogonal maps with walls beyond
  collocation.** The collocation star covers them (orders 4 and 6, wall
  rows 2 and 3, tensor materials, boundary star); others are optional.
- **New: XDMF subdivision of curved cells.** `p^n` linear sub-cells per
  cell need form data on the sub-cells, so it comes with
  `ProxyLocation::Nodes` (point values at the coordinate nodes), not
  implemented yet.
- **Fix: barycentric dual vertices in output.** The interpolant and
  `ProxyReconstruction` still read dual-hosted values at reference centres,
  and `declib.post` draws reference-centre dual cells (`O(h²)` offset).
- **Fix: reloading separable meshes.** A separable mesh reloads like any
  analytic mesh; its saved vertex planes would allow a separable reload
  with interpolated axis maps.
- **Fix: reloading orthogonal meshes.** Without its map an orthogonal
  analytic mesh becomes its CG interpolant, which is never orthogonal, so
  the diagonal star needs the map passed again.

## 9. Operators, solvers and graphs

### Next

- **Fix: `layout_identity` and `fiber_map` check sizes, not geometry.** Two
  spaces of equal sizes whose cells are numbered differently pass. A check
  that the cells correspond needs the stag layouts of both spaces.

### Later

- **New: user functions on values.** Value-wise maps take built-in
  functions only; a user functor (`PointwiseMap::create` with `on_values`)
  and Python callables on values are not offered.
- **New: a stage-diagonal preconditioner helper.** An operator from
  `NonlinearOperator::from_functions` without linearizations is solved by
  JFNK with `PCNONE`; stacked implicit Runge-Kutta stages could use the
  stage-diagonal blocks of a per-stage linearization.
- **New: more scalar leaves.** The TRiSK energy pairings and the cross
  pairing are not scalar leaves; `integral` takes scalar 0-forms and
  n-forms only (bundle-valued forms are integrated per component by the
  caller).
- **New: Python access to the `EPS`** (needs slepc4py).
- **New: more eigenproblems.** Only the nearest eigenvalues to a target;
  spectrum slicing (`EPSKRYLOVSCHUR` with `-eps_interval`) and polynomial
  or nonlinear eigenproblems are not wrapped.
- **Fix: the default eigen factorization.** Without MUMPS, PETSc's LU
  (redundant on several ranks) does not pivot and gathers the whole matrix
  on every rank; `-st_pc_factor_mat_solver_type superlu_dist` or an
  iterative `-st_ksp_type` are the alternatives.
- **Fix: Anderson restarts and history.** No restart and a fixed depth
  (PETSc's restarts on stagnation; GEMINA-DEC's energy-conserving step did
  not need it); a rejected mix keeps its differences in the history.
- **Fix: one-component multi-form views** carry no boundary data or
  exterior values; operators on them that need those override the form
  methods too.
- **Fix: fold the `MultiOpPtr` functions into `OpPtr`.** `transpose`,
  `block_diag`, `identity` of a `MultiFormSpace`, `apply_essential` and the
  `MultiOpPtr` overloads of the problems remain beside the `OpPtr` ones,
  and `NonlinearOperator::jacobian` still returns a `MultiOpPtr`.

## 10. Output: checkpoints and plots

`CheckpointFile` (HDF5 meshes and forms), `ProxyReconstruction`,
`write_xdmf` and `declib.post` exist.

### Next

- **Fix: check the XDMF output in ParaView by hand.** Needs a person with
  ParaView. Checked with VTK's XDMF2 reader only (3D grids and vector
  proxies are right; 2D grids land in VTK's y-z plane). Open
  `advection.xmf` (from `examples/advection.cpp`) and `heat.xmf` (from
  `examples/checkpoint.py`) in ParaView and add a screenshot to
  `docs/user-guide/checkpointing.rst`. Done when: the screenshot is in the
  docs and any problem it shows is fixed.
- **Fix: datasets without the repeated periodic plane.** On a periodic axis
  the last plane repeats plane 0, which readers outside DecLib++ must drop.
  Write datasets of the true extent with an HDF5 hyperslab writer instead
  of the DMDA `VecView`, bump `declib_format_version` to 3 and keep reading
  versions 1 and 2, in C++ and `declib.post`. Done when: new files have no
  repeated plane and old files still load.
