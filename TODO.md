# TODO

Remaining work on DecLib++, roughly in the order it is expected to happen.
Each item says what is missing and how to know it is done. When you finish,
start or discover an item, update this file in the same pull request, and
move finished capabilities into the status list of `README.md` (see
`AGENTS.md`).

Interfaces that are declared but not implemented throw when they are built:
`HodgeScheme::HighOrder` with a material, on `BoundaryHodgeStar` (except
`Sbp`) or on mapped geometries (except `Sbp` on orthogonal maps), full tensor materials on the diagonal star unless they
are diagonal along the grid lines, materials on boundary Hodge stars, the
diagonal star on non-orthogonal mapped geometries,
`CovariantExteriorDerivative` with a connection whose transport is not the
identity, and `Backend::Plex` spaces.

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

## Kernel fusion and code generation

A `ComposedOperator` runs one kernel and keeps one intermediate form per
node; only chains of pointwise operations are fused. The baseline in
`tools/studies/stencil-dsl/` (`FINDINGS.md`) measures 30 to 60 times
between a composed operator and the single generated-style kernel of the
same expression, of which fusion alone is 3 to 6 times.
`plans/TODO-stencil-dsl.md` plans a stencil representation that operators are
lowered to, a compiler that fuses, hoists and differentiates it (tangent,
gather-form adjoint and second-order kernels, Jacobian assembly), and
generated Kokkos kernels compiled at run time or ahead of time, with the
node-by-node evaluation as reference and fallback. Chris decided its
questions in review on 2026-12-17 (its section N); its eight steps run on
his go. The end state (Chris, 2026-12-17): every operator of DecLib++ and
GEMINA-DEC is written through this machinery, with no hand-written
operator kernels, and so is fully differentiable; the derivative gaps
listed below ("Differentiable operators" and the transport and TRiSK
sections) are closed by lowering those operators (the plan's section
F.1), and an audit (step 8) checks it and closes the plan.

The first step is in (pull request #173): the stencil representation (`src/ir/`, the
developer page `docs/developer/stencil-representation.rst`), the lowering
of d, the diagonal Hodge star, pointwise and value-wise maps, linear
combinations and fused chains, and a host evaluator checked against the
node-by-node evaluation. Step 2 runs as three pull requests. The first
(2a) is in: generated Kokkos kernels (`src/ir/emit.*`), compiled at run
time and cached on disk (`src/ir/compile.*`), `ComposedOptions`,
`Evaluation`, the `-declib_kernels` option and `explain()`, in C++ and
Python. The second (2b): groups of consecutive nodes in one kernel
(`src/ir/group.*`: inlined values guarded at walls, halo analysis and
splitting), tiles of rows, the diagonal inverse lowered; the Laplacian
with a cubic term runs within 1.2 times the hand-written fused kernel on
one thread (operator B waits for the cup products, step 4). The third
(2c): kernels linked ahead of time (collected with `DECLIB_KERNEL_COLLECT`,
added with the CMake function `declib_add_kernels()`, looked up before the
cache) and a precompiled Kokkos header for run-time compilation; step 2
is complete. Step 3 (derivatives) runs as three pull requests (Chris,
2026-12-17). The first (3a): derivatives of statements
(`src/ir/derivative.*`: tangents by forward mode, adjoints in gather form
with guards at walls, stop-gradients), transposes and local derivative
nodes lowered, the derivative operators built with the operator's options,
and the Jacobian products of compiled operators through them. Not lowered
yet: transposes of operators that read or write natural data, and sums
with data (step 4, regions at walls). The second (3b): generated
assembly (`src/ir/assemble.*`): every matrix of a compiled composed
operator (linear graphs, bilinear operators with one argument frozen,
Jacobians and their blocks, transposes, Jacobians of derivative graphs)
is filled by a generated kernel from the tangents of the inlined
statements into a COO pattern built once, and refilled in place. Blocks
with an opaque node on their paths (Picard linearizations, data at walls,
operators that do not lower yet) stay on the matrix products until steps
4, 5 and 7 lower them. The third (3c): `derivative_benchmark -evaluation`
(compiled rows: Jacobian products 10 to 20 times and assembly 3 to 5
times faster for graphs that lower), and composed functionals with
`ComposedOptions` (gradients through the compiled adjoint operator,
compiled Hessian actions); step 3 is complete. Measured and left to
step 6: the compiled evaluation of `⋆⁻¹d⋆d u + u³ + eᵘu` costs about
twice its compiled tangent. Step 4 runs as five pull requests (Chris,
2026-12-18): 4a walls and boundary data, 4b cup and fiber products, 4c
the material star and the high-order stars, 4d the TRiSK operators, 4e
scalar nodes as reductions. 4a: statements over the cells outside the
domain (the data part of a node), so the transposes of d on dual forms
at walls write their data parts, the sums with data of derivative graphs
and the essential-boundary projection lower, and the derivative graphs
and Jacobians of adjoint graphs at walls are compiled and assembled by
generated kernels. 4b: the cup products (straight, adjoint, Whitney)
and fiber products lower (guards on a subset of the axes where a term's
range ends at a wall; the rows on extended boundary cells write the
natural data of the result as faces, completed across ranks as
`set_boundary_values()` does), and the operator B of the benchmark
compiles to one kernel within 1.07 to 1.40 times the generated-style
kernel. Still node by node: the derivatives of cups that read or write
natural data (dual forms at walls), and frozen-argument wedges as linear
nodes (`fix_left`/`fix_right`). 4c: one-dimensional tables in the
stencil language (kernel interface version 7); the high-order stars
applied forward (Pam, Full, Sbp with their wall closures) and
`MaterialHodgeStar`/`material_mass` on rectilinear geometries lower, so
their derivatives in the coefficient are compiled and assembled. Still
node by node: the Sbp star on mapped geometries (assembled), the material
star on mapped geometries (each sample carries the map's volume factor),
the Krylov inverses (step 7). 4d: host-assembled matrices lower as
stencil rows (`ir::MatrixStencil`: uniform weights as constants, the others
as coefficient fields), and with them the TRiSK R, W, Phi, kinetic energy
and mass flux (diagonal star), and the density-weighted velocity of order 2
on periodic grids. Still node by node: the Hollingsworth and Custom
kinetic energies, the mass flux with a non-diagonal star, W's slot columns
on open faces, the density-weighted velocity with walls or of order 4. 4e:
reductions in the stencil language (sums, maxima and minima over the ranks,
entries of a GlobalSpace) computed by a reduce kernel before a step's
statements, so forms scaled by pairs, inner products, integrals, sums,
maxima, minima and numbers lower, with their tangents and adjoints. Still
node by node: the derivatives of a maximum or minimum in the form it reads
(a point covector), of a node whose scaled form its scalar also reads, and
the composed functionals' own values (scalars, not forms). 5a: the
extrusion interior product lowers on periodic rectilinear pencils
(centered, upwind, the WENO family, TENO, adaptive order; sign, tanh and
algebraic switches; fixed or domain-mean epsilon, the latter a reduction),
with compiled tangents, adjoints and generated Jacobian assembly. Still
node by node: block, directional and sector stencils, mapped and
irregular grids, walls, adaptive TENO cutoffs (5c, 5d). 5b, first part: the TVD limiters, MP5, PPM, the MP
clip and THINC-BVD lower (their comparisons as selects). 5b, second part:
the positivity bound and mixing ratios lower, and MP5 and PPM have piecewise
derivatives on periodic axes of regular cells (their WENO5 fallback, which
reads the domain-mean epsilon, runs only next to walls and irregular
cells). 5b, third part: reference states (offset and ratio, centered or
supplied face values, one pass or two) lower, their face values computed in
the statements. Their nodes' derivatives in the vector field are
approximate (and in the form with a bounded ratio reference), so those
derivative graphs stay node by node, though the statements have piecewise
derivatives: node derivatives to add before the audit (step 8). 5c, first
part: block, directional and sector stencils lower on periodic axes through
the loop node (a dot of a matrix table's row over a pack of values: the
blocks' least-squares maps and indicator matrices), with compiled tangents
and Jacobian assembly; the adjoints of their nonlinear weights compile
since 6c, their partials stored first. 5c, second
part: the limited linear blocks (Barth and Jespersen), the face bound, the
mixing ratios and the offset and ratio references on blocks lower too
(compiled tangents, Jacobian assembly, and adjoints for the limited linear
blocks). 5d runs as four pull requests: the frozen extrusion node, the Lie
derivatives and their composites, the extrusion at walls, the boundary data
nodes. 5d, first part: the frozen extrusion node E(s, omega; w, beta; rho)
and its transposes lower with every scheme the interior product lowers
(also the face bound on blocks and the mixing ratio with the carrier as an
input), so `frozen_apply()` of the Picard linearizations compiles with its
derivatives in the coefficients; kept node by node (too large to compile;
6c's stored partials now make room for them): the transposes of weighted
blocks in the frozen node, the adjoints of a mixing ratio in its nonlinear
inputs, the derivatives of the limiters' transposes; the generated assembly
of a node with a domain-mean epsilon (a
step with reductions). 5d, second part: `LieDerivative` (every degree, the
gradient and adjoint fiber terms, mixing ratios, references of n-forms),
`lie_derivative()` and `SkewLieDerivative` lower on periodic grids as one
step each (their graphs inlined, `ir::lower_subgraph()`; linear composites
through `LinearOperator::lower()`'s expansion of `frozen_apply()`'s
lowerable operators); kept node by node: a density-weighted velocity and
the reference of a k-form, k < n (forms `apply()` refreshes), and the
transposes in the skew form and the adjoint fiber term where the grid has
fewer ghost layers than twice the extrusion's reach. 5d, fourth part
(done before the third): exterior values are a part of every field of the
stencil representation (reads of exterior values, statements that write
them on the ghosted box), and the boundary data nodes lower with their
derivatives: `with_exterior_values`, `with_natural_values`,
`with_boundary_values` with constant data, `impose_inflow` and its
Jacobian, the data sums of derivative graphs, the generated assembly of
graphs through them. Kept node by node: `with_boundary_values` whose data
are an argument or a parameter and `boundary_values` (forms of the boundary space, off the grid),
the transposes of natural data whose corners are derived (where two walls
meet: `natural_data_transpose()`), the SAT forcing of `SkewLieDerivative`.
5d, third part: the extrusion at walls lowers for the pencil schemes on
uniform primal cells with primal-hosted forms (the faces' wall classes as
branches on tables, the velocity samples' order fallbacks as weight
tables, whether a form has exterior values a run-time flag), with its
tangents, adjoints and generated Jacobian assembly. Kept node by node at
walls: forms hosted on the dual complex (cut cells), block stencils, the
frozen extrusion node, mixing ratios, reference states and scaled or held
densities, the Lie derivatives, mapped and irregular axes, and the
derivatives of MP5 and PPM (their WENO5 fallback holds the domain-mean
epsilon fixed: step 8). Step 5e runs as three pull requests: the PV flux
and the ratio, the TRiSK closures as graph nodes, the N.6 measurements.
5e, first part: `TriskQ` and `MassFluxRatio` (operators and graph nodes)
lower with their edge values and depths computed in the kernel, and their
nodes are exact in the potential vorticity and the mass for WENO as well
(`TriskQ::exact_jacobian_left()`, `MassFluxRatio::exact_mass_derivative()`).
Still node by node: the `LoopMean` wall rule, Q's slot columns on open
faces, derivatives in an input that another input of the node also reads
(`MassFluxRatio::node(h, F, F)`: one derivative node per input slot), and
the Jacobians of their adjoint graphs. 5e, second part: the TRiSK closures
are graph nodes (`TriskWallClosure::wall_bernoulli_node`,
`radiation_bernoulli_node`, `circulation_tendency_node`,
`TriskOpenBoundary::open_pv_node`, `radiation_flux_node`), run node by
node: lowering them means statements on the outside cells (one site per
wall, a few reads each), left for the step 8 audit.
5e, third part: the N.6 measurements (`derivative_benchmark -part startup`,
`tools/studies/stencil-dsl/results-step5e-n6.txt`); compiled evaluation
is the default since (Chris's decision; the test suites pin node by node
with `PETSC_OPTIONS=-declib_kernels pernode`; `-DDECLIB_TEST_KERNELS=compiled`
drops the pin, as the weekly `CI (compiled kernels)` workflow does). Found
there: the WENO5 ratio and the derivatives of reduction-scaled graphs are
slower compiled than node by node per application (step 6); the TRiSK
matrix stencils, rebuilt with every new operator, are built once per
operator already. Step 6 runs as four pull requests (Chris, 2026-12-20).
6a, the schedule: a cost model chooses per value between inlining and
materializing (`ComposedOptions::schedule` overrides it; until then every
value within the halo was inlined, 1.4 to 4.4 times slower for expensive
values read at every neighbour), groups run past opaque nodes that read
none of their values, and the per-node kernels compile only when a
linearization needs them. 6b, rolling buffers: on host backends a value
read at a few offsets (a face value read by the two cells it separates)
can be computed once per point into a buffer of the reading loop, by the
cost model or `Schedule::Buffer`; the values inside the Lie derivative
composites and the TRiSK PV flux's edge values are temporaries the
emitter buffers or inlines (the 1-form Lie derivative no longer computes
its face values once per component). 6c, buffered adjoints: a gather-form
adjoint takes the partials of each statement by one reverse sweep and
keeps them as temporaries that host kernels buffer, or, where the expanded
adjoint reads beyond the ghost layers (WENO-Z5 at three ghost layers, the
nonlinear block weights), computes them into storage first and gathers
them after a ghost exchange (WENO5-Z interior product adjoint 33 to 5.3
evaluations, mixing ratio 268 to 3.2, blocks 16 to 8.6, compiling where
they stayed node by node); nodes with temporaries of their own (TriskQ's
edge values, the Lie derivative composites) are differentiated through
them (WENO5 PV flux tangent 12 to 3 evaluations, APVM adjoint 13 to 4.4); a slot that shares its field with
another (`MassFluxRatio(h, F, F)`) differentiates; derivative nodes reuse
the forward nodes' reductions. Left: at walls with three ghost layers the
WENO-Z5 adjoint in the density stays node by node (its exterior parts keep
their expanded expressions), and the items of 5d above; the mass-flux
ratio adjoint is slower compiled (2.6 ms) than the node's own (1.4 ms),
its six stored partials per face cost more than they save. 6d, which
completes step 6: statements at walls run a second body on their interior
box (wall tables as constants, no conditions), coefficients uniform on a
stratum (measures on uniform grids) are run-time scalars, and small whole
powers are products (WENO5-Z with walls 1.15 times its periodic time,
was 1.9; centered4 extrusion 0.44 -> 0.09 ms). One loop nest per kernel
without buffers and tiling across kernels were measured or reasoned out
and not done (see the plan's 6d entry). Step 7 runs as four pull requests
(Chris, 2026-12-22): `StencilOperator`, the low-order metric stars as rows,
the high-order stars and cross pairings, GEMINA-DEC's host-loop nodes. 7a:
`StencilOperator` in C++ and Python (`declib.stencil`,
`dl.stencil_operator`): operators written as statements, with the action,
derivatives, transposes, second derivatives, generated assembly, linearity
and derivative quality derived from them; the stored partials of a
gather-form adjoint are now read guarded at walls, as its expanded terms
were. Left for users: statements that read or write natural boundary data
or exterior values, reductions and tables in the stencil language (the
internal statements have them). 7b: the sparse Galerkin (Whitney and the
MGD bases of orders 4 and 6), discrete geometric and metric-averaged stars
applied forward lower as the rows of their assembled matrices
(`ir::MatrixStencil`, the metric weights as coefficient fields); the MGD
wall columns that read natural data come along as entries sent to the
owners of their rows, read unguarded, and the transposes write the data
part of the covector gathered over the owned rows and folded over the
ranks (their columns reach along two axes, which from the far cells of
the ghosted box leaves the ghost layers), as are those of the adjoints of
derivative nodes whose terms reach along two axes (the extrusion at
walls). Still node by node: the boundary stars (`BoundaryHodgeStar`, on
boundary spaces, which the stencil representation has no fields for).
7c: the collocation stars (Mass and cross-paired, the metric on either
side) and their cross pairing run as chains of generated kernels
(`LinearOperator::kernel_chain()`: point values, metric, one kernel per
Chebyshev sweep, a ghost exchange between them), the MGD cross pairings
lower as rows, and the inverse stars stay solves, whose matrix the
generated assembly fills. Left: a chain does not fuse with its
neighbours; in 3D with walls it is 1.2 to 2.6 times slower than the
matrices on the host, which run there by default (`-declib_chains`), so
the matrices cannot go in step 8 before its wall rows are faster; the
stars' own `apply()` still runs the matrices (step 8). 7d, the DecLib part:
statements can call C++ code at every point (`PointFunction`,
`Stencil::call()`), for the iterations and adaptive quadratures of
GEMINA-DEC's cell and face kernels, and `where_defined()` states the domain
of definition of a value. Left: such functions run on the host only.

The three changes that the baseline found and that need no compiler (row
loops and a factor computed once in `StencilOp`, owned values written
directly, kept temporaries in `Compose` and `Combination`) are in pull
request #172: `d u` on 128³ cells went from 106 to 17 ms on one core and
the composed Laplacian from 499 to 159 ms, against 13 ms for its
generated-style kernel.

Left out of the plan by Chris's decisions, to explore at a later time:

- MLIR (the xDSL `stencil` dialect as an exchange format or a backend,
  LAPIS as an emitter of Kokkos source) and XLA (a JAX export as an
  independent oracle for derivatives). The plan's sections C and I.3 keep
  the assessment that was made of them.
- Time steppers as parts of expression graphs (a stage or a whole step as
  one composed operator), which would let stages fuse and be tiled in
  time. Time integration lives in user libraries today.

Done when: the plan's steps are merged and `plans/TODO-stencil-dsl.md` is
marked finished (it is kept).

## Wedge products involving twisted forms

The straight ∧ straight cup product (with trace values on the dual complex),
the straight ∧ twisted product `AdjointCup` and the twisted ∧ twisted
product `WhitneyCup` exist, and so do the TRiSK operators R, W (derived from
R), Phi, `KineticEnergy`, `MassFlux`, the PV helper, the PV flux `TriskQ`,
the upwinded mass flux `MassFluxRatio`, the wall closure `TriskWallClosure`
of `twisted_on_primal` and the shallow water example
`examples/trisk_shallow_water`, and the kinetic energies against the
Hollingsworth instability (`PhiScheme::Blended`, `Hollingsworth`,
`Custom`), and open boundaries for both mappings (the plan
`plans/TODO-trisk-cup-products.md` is finished): the study
(`tools/studies/trisk-open-boundaries/`) shows exact balance laws with
explicit boundary weights of W and energy-stable radiation conditions;
`twisted_on_primal` takes open faces in `TriskW`, `TriskQOptions::open` and
`TriskWallClosure` (`set_radiation_bernoulli`, the open
`wall_circulation_tendency`), `straight_on_primal` the slot fluxes (natural
data of F̃, read by W and Q) and `TriskOpenBoundary` (boundary Bernoulli
value, inflow PV, radiation).

Found in the open-boundary study:

- Not measured: open boundaries on mapped grids (the boundary weights are
  combinatorial and should carry over), the upwinded mass flux ratio on
  open edges (ĥ from inflow data), the Hollingsworth cross average next to
  open edges.
- With `straight_on_primal`, the momentum equation next to a wall is
  O(1) inconsistent for a depth gradient normal to the wall: a steady
  geostrophic channel flow has |u_t| = f U / 4 on the edges leaving the
  wall, at every resolution, in closed and open channels alike. The half
  dual cell's mean depth sits a quarter cell inside the wall, so `d B`
  along those edges sees 3/4 of the depth difference. `twisted_on_primal`
  is first order there. A fix has to keep the energy identity (B is the
  derivative of the energy in h); not designed.
- Flather-type conditions reflect obliquely incident waves (2e-3 to 6e-4
  of the energy of a hump at 20 cells per unit length); higher-order
  absorbing conditions are not studied.

Found while adding the Hollingsworth kinetic energies:

- The linear stability study covers uniform periodic grids only. Whether
  the cross weight 1/4 that makes the energy-conserving TriskQ neutrally
  stable stays stable on stretched or mapped grids and next to walls (the
  cross average replaces a missing neighbour by the edge itself) is not
  measured.
- The HKRB cross average needs the diagonal Hodge star (it scales by the
  star weights); a Galerkin-star version would need another symmetric
  scaling.
- `PhiScheme::Custom` takes terms of mapped velocities, not per-cell
  quadratic forms `M_c`; the sum rule `Σ M_c = ⋆` is not checked for user
  terms.
- Only the energy-conserving Q has a matched kinetic energy. Q^PE / Q^DBL
  (below) would need their own cross weights.

Found while adding `MassFluxRatio`, `TriskWallClosure` and the example:

- The example checks the conserved quantities only. The comparisons of the
  plan (F.5) against reference solutions with walls (a coastal Kelvin wave
  in a channel, a steady geostrophic basin state) and a steepening-wave run
  comparing centred and upwinded depths are not written yet.
- `MassFluxRatio` reconstructs the depth with its own upwind and Jiang-Shu
  WENO3/WENO5 along the line of twisted 2-cells (as TriskQ does), not with
  the reconstructions of `src/stag/interior.*`: no TENO, limiters,
  `FaceBound::Positive` or exact WENO derivative (`mass_derivative` freezes
  the weights). It reconstructs in index space, so on stretched or mapped
  grids the WENO depth is not the higher-order face value.
- The ratio is 1 on edges whose stencil reaches a wall-cut cell
  (`straight_on_primal`), which keeps Kelvin exact but leaves the depth
  centred next to walls; an extended cut-cell face density would upwind
  there too.
- `TriskWallClosure` needs a Hodge star that keeps the wall flux zero when
  the wall-crossing velocities are zero (the diagonal star); with a Galerkin
  star on a non-orthogonal map the wall flux would need its own constraint.
- Shallow water tendencies are user code (example and tests); there is no
  composed operator for the whole system yet. `MassFluxRatio::node` and
  `TriskQ::node` make the ratio and the PV flux graph nodes of the state
  (exact in h and in q, F for every reconstruction, the WENO weights
  differentiated), so a user graph of the tendencies has Jacobians; with
  compiled evaluation both run as generated kernels.

Found while adding `TriskQ`:

- The potential-enstrophy (Q^PE) and doubly conserving (Q^DBL) coefficients
  are not implemented.
- `TriskQ` is a `BilinearOperator` of (q, F); the velocity that APVM and
  WENO read is held by reference, so composed operators built from it leave
  its derivative out of their Jacobians. `TriskQ::node` (velocity as an
  input) has it: `velocity_derivative` for APVM and for WENO with
  `QWenoUpwind::Smooth`, zero for WENO by the sign. The nodes
  read the owned values of the velocity, not its boundary values.
- The WENO edge values use their own Jiang-Shu WENO3/WENO5 in index space,
  not the reconstruction framework of `src/stag/interior.*` (whose kernels
  are tied to the extrusion geometry), so the WENO variants, epsilon scaling
  and TENO of `ReconstructionOptions` are not available for Q yet; exact
  Jacobians in the WENO weights neither.
- APVM on non-orthogonal maps adds the two along-direction terms only (the
  twisted edge and the edge are not perpendicular there).

Found while adding `AdjointCup`:

- `AdjointCup` with `twisted_on_primal`: rows on primal wall cells leave out
  the cup terms that read the test form's extended cells, so they are
  inconsistent where the straight argument is nonzero on dual cells cut by
  the wall (2D 1∧1: three quarters of the value). Kept, with exact
  Frobenius (Chris, 2026-12-10): Frobenius fixes every primal row, and
  attributing those terms to the first interior dual layer made the rows
  consistent but broke the Leibniz rule.
- `AdjointCup` with `straight_on_primal`: wall rows are first order (half
  cells with one-sided sums). Using the boundary data of the twisted
  argument in the wall rows could recover second order, at the price of a
  boundary term in Frobenius. The plain variant throws on grids with walls
  (inconsistent wall rows).

Found while adding `WhitneyCup`:

- With `straight_on_primal` the rows next to walls are not consistent: the
  Whitney complex counts the half dual cells at walls as whole cubes, so the
  hat of the first dual vertex covers three quarters of its primal cell
  (`1 ∧ x` gives 3/4 of a constant 2-form there, 9/16 in box corners).
  Merging the hats of extended vertices into their interior neighbours (as
  the MGD dual basis does at order 2) would make the rows consistent, but
  the test forms would then no longer commute with d, so the Leibniz rule
  would likely go; the TRiSK `Metric` R of the plan weighs half cells by
  their measure instead.

Done when: the agreed schemes are implemented as `WedgeScheme`s, with tests
of the identities each one claims (Leibniz rule, graded commutativity,
associativity where they hold) and their convergence rates.

## Non-diagonal Hodge stars

`HodgeScheme::HighOrder` works on rectilinear grids (orders 4 and 6, `Pam`
and `Full` variants, one sparse stencil per primal-dual pair and its Krylov
inverse, symmetric truncation at walls on both layouts; the `Sbp` variant
with summation-by-parts wall blocks on both uniform layouts, its sparse
boundary star, norm-weighted natural data and the `star_reduction` helper
for dual-hosted data).
`HodgeScheme::Galerkin` (Whitney mass matrices) works on rectilinear and
mapped geometries, in both directions, with scalar, diagonal and full
tensor materials. `HodgeScheme::DiscreteGeometric` (Codecasa–Specogna–Trevisan
piecewise-uniform cell matrices, with zero-sum face corrections) works on
the same geometries, and so does `HodgeScheme::MetricAveraged` (the
Toy–Nair metric conversion generalized to every degree: a point stencil
with four-point averaged cross terms).
Galerkin stars of order 4 and 6 from the mimetic Galerkin difference
(MGD) basis (the Whitney star is its order-2 member) work on rectilinear
and mapped geometries, high order up to walls: the mass matrix
(`HodgeOptions::mgd()`, `HodgeStar::mass()`) by default, and the
cross-paired variant (`GalerkinVariant::CrossPaired`,
`HodgeStar::cross_pairing()`, `CrossPairing`) that keeps cell integrals on
both grids and is symmetric in its own pairing, with a solve in each
direction; CG coordinates of degree 4 and 5 (with `AnalyticGeometry`
`checkpoint_degree`); each nonzero assembled once (per-row sums,
tensor-product rows on rectilinear grids without a material,
sum-factorized cell integrals in a coloured Kokkos kernel elsewhere); the
opt-in matrix-free `M` (`HodgeOptions::matrix_free`; assembled by
default); exact tensor-product solves (the Mass inverse on rectilinear
grids, the cross pairing everywhere), also on grids split between ranks;
the MGD boundary star (`BoundaryHodgeStar` with MGD options, the mass form
for both variants); and the MGD `ProxyReconstruction` (`order` 4 or 6).
The plan `plans/TODO-mgd-hodge-star.md` (complete) records Chris's decisions
(its section J) and what each step built and measured.
Open:
- Order 8 (MGD degree 7): likely too expensive for actual use; can be
  added if needed (the tables and kernels take `p` up to 5 now).
- A cross-paired boundary star (`P_F^{-T} M_F` on each face): the dual
  basis of a face reads natural data at its ends (box edges and corners),
  which boundary spaces do not hold; the boundary star gives the mass form
  for both variants, so the dual-hosted boundary cochains are
  basis-weighted integrals, not cell integrals.
- The MGD proxy next to walls is order `p` for forms of degree 1 and up
  (the edge functions reproduce degree `p - 1`), `p + 1` for 0-forms.
- Primal-hosted problems with essential data in the nested cross-paired
  form are first order; the documented route is the block form multiplied
  by `P^T` (the Mass finite element system).
- The Kokkos kernels have run only on the OpenMP and Serial backends (no
  GPU in CI); the metric factors are host callbacks evaluated serially
  (they dominate the matrix-free build); the matrix-free apply costs 5 to
  7 times the assembled product on CPUs (order 6, 3D); the assembled
  order-6 3D build is bound by the memory traffic of its dense rows (about
  3 300 nonzeros per row for 1-forms).
- The 1D factors of the reference grid as preconditioner of the Mass
  inverse on mapped grids (CG with Jacobi now, 0.3 s per application for
  1-forms at order 4 on a curved 16^3 grid).
- Cross-paired star at order 2 on bounded grids: its codifferential is
  the finite element adjoint up to the walls (natural-data dual wall
  functions in the cross pairing and in the dual mass matrix), but the
  rows of the star next to the walls stay first order (the wall rows of
  the Whitney cross pairing).

The collocation star (`HodgeScheme::Collocation`, orders 4 and 6, plan
completed, kept as `plans/TODO-cross-paired-collocation-star.md`) is the high-order form of the metric-averaged star:
the mass matrix is a quadrature at the staggered points (the `Sbp` star on
rectilinear grids and orthogonal maps), and a metric-free pairing built
from the deconvolution stencils turns it into a star between cell
integrals that is symmetric in that pairing. The study is in
`tools/studies/cross-paired-collocation/`. Chris's decisions (2026-12-09
and 2026-12-10): a scheme of its own with `CrossPaired` (default) and
`Mass` variants; metric stencils `Averaged` (default, positivity check),
`Collocated` and `Split`; fixed Chebyshev polynomials for the pairing
solves on periodic and bounded axes (not Krylov solves, not banded LU);
the 4/2 and 6/3 summation-by-parts closures at walls (full order at walls
stays with the MGD stars); metric on the primal side only; orders 4 and 6;
the forward star writes the natural data of its result and the
codifferential is `M^{-1} d^T M`; scalar and tensor materials. Open:
- The collocation boundary star is the mass form for both variants. The
  cross-paired face star (`S~^{-1} T G` along the face's tangential axes,
  cell integrals on the boundary dual cells) has values at the ends of a
  bounded face (the box edges and corners), and boundary form spaces have
  no slot for them; on faces whose tangential axes are periodic it would
  be square. Chris decided (2026-12-11): the mass form only; the
  cross-paired face star would first need natural data on the box edges
  of boundary spaces.
- The collocation operators are assembled on the host in global COO
  indices on an extended point space (`G`, `T`, `S~` per axis and
  stratum) and held as Kokkos matrices; `M = G^T (H T) G` and `R = T G`
  are applied as sparse products, never assembled. Still to do: the
  Chebyshev terms of the forward star (12 to 34 per dual axis, one
  `MatMult` and one ghost exchange each on a sub-vector) as sweeps along
  grid lines, several terms per exchange, and with the pencil swaps of
  the distributed MGD tensor solves (PR #103 and its follow-up) on
  distributed axes; the dual-sourced stars solve with `M` by CG with
  Jacobi (about 20 iterations on the wavy map), where the tensor-product
  `M` of the reference grid would be a better preconditioner (the same
  open item as the MGD mass inverse on maps); the assembly loops
  themselves (0.4 to 1.9 s in 3D at 24 cells) are host code.
- Collocation Maxwell example with walls at orders 4 and 6: the example
  `examples/collocation_maxwell.cpp` runs periodic at high order and puts
  its perfectly conducting cavity at order 2 (metric-averaged star), because
  of the walls limit below. A high-order cavity with explicit stars waits
  for an energy-conserving closure.
- Dual-side collocation star with walls, a known limit (Chris chose to
  build it and document it, 2026-12-16): the star is symmetric in the cross
  pairing only through the interior rows of the pairing, while the
  summation-by-parts norm gives the wall points weight. So a scheme that
  mixes the two sides and relies on the adjointness of `d` and `d~` through
  the full pairing (Maxwell with `H` on the primal side and `E` on the dual
  side) is not energy-conserving with walls at orders 4 and 6 (complex
  eigenvalues, eigenvalue rates 2.1 to 2.9); periodic grids and order 2
  are exact. Tables with zero wall weight fix the energy but make the
  eigenvalues first order (`tools/studies/cross-paired-collocation/FINDINGS.md`,
  section 7.6). An energy-conserving high-order closure is open.
- Collocation star with walls: the edge and corner values of the natural
  data (written by the forward star, read by the pairing) are not seen by
  `Form::boundary_values()` or the boundary form space, and only
  `set_boundary_values(region, omega, kind, options)` fills them for an
  argument; the plain overloads, `NaturalCondition::value` and
  `set_natural_values` derive them from the faces, as for every dual form
  (rate 2.2 to 2.5 instead of 3 at order 6). The
  nested codifferential `star^{-1} d~ star` of primal-hosted forms differs
  from `M^{-1} d^T M` by a boundary term in the natural data the star
  writes; `codifferential()` uses the latter (no-flux conditions).
  `codifferential()` and `hodge_laplacian()` drop the data the forward star
  writes into their intermediate forms (zero data, consistent transposes);
  user compositions such as `d~ star` read them, which `apply_transpose()`
  and `assemble()` do not track.
  `UniformDual` at order 6 needs 19 cells per bounded axis and is
  pre-asymptotic below about 50 in 1D.

- Galerkin, discrete geometric and metric-averaged stars: assembled once
  on the host from batched map and Jacobian calls; the precomputed device metric data (with
  distributed CG nodes) would move them to Kokkos kernels.
- Discrete geometric star in 3D: the face-type construction (stars from
  faces, and from dual faces) passes the patch test only where the faces
  are planar; its face-local zero-sum correction cannot cancel the defect
  of a twisted face. A global solve for the virtual face points (zero-sum
  across all cells) may close that gap. Edge types (and every 2D star)
  are exact on any cell. Dual faces cut at a wall are not corrected, and
  dual cells cut at a wall use only domain dofs (no natural data), so the
  dual-sourced stars are first order in the max norm there.
- Metric-averaged star: positive definiteness is proved only through
  scaled diagonal dominance, which fails on moderately skewed 3D grids
  (row sum 1.24 on the perturbed test map); there it rests on a Lanczos
  estimate of the smallest eigenvalue (0.48 there), which is not a proof.
  A local criterion that sees the whole compound metric at a point (with
  constant metric the star is positive definite for any skew) would make
  the check rigorous and cheaper. Its cross terms use reference boxes, so
  with barycentric dual vertices they differ from the dual cells by
  `O(h^2)`.
- An `is_symmetric()` query on operators is not added yet; the
  Galerkin, discrete geometric and metric-averaged stars' inverse
  directions use CG on their matrices directly.
- Galerkin star with barycentric dual vertices: the dual-sourced direction
  integrates over the images of the reference dual boxes, not over the
  barycentric dual cells (`O(h^2)`).
- Galerkin star of order 2: the stars that involve dual cells cut at a
  wall (the Whitney functions of the extended boundary cells merged into
  the inner ones) are first order in the max norm there, like the diagonal
  star. Reading the natural boundary data instead, as the MGD stars of
  order 4 and 6 do, was measured and not taken (Chris, 2026-12-08): it
  changes what the wall rows hold (weighted integrals over 3/4 of the
  cell in 1D) without improving the order.
- `HodgeScheme::HighOrder` with a `Material`: the diamond weights do not
  commute with the stencil; a symmetric `W^{1/2} S W^{1/2}` form is the
  likely answer.
- `HodgeScheme::HighOrder` for `SkewLieDerivative`, which needs a diagonal
  star.
- Symmetric high-order Hodge star closures reach second order at the walls
  (4/2 and 6/2) and third-order Poisson only on the shifted layouts
  (`AxisLayout::ShiftedDual` / `ShiftedBoth`: moved vertices next to each
  wall, closure tables from `tools/generate_hodge_closures.py`). Still
  open, as future research (studies in `tools/studies/sbp-wall-closures/`):
  - the wall vertex cell stays decoupled (essential conditions need it),
    so its row is first order and Neumann Poisson stays second order; a
    different treatment of the cut dual cell would lift it;
  - 6/3 (third order at the walls with order 6) was not reached with up to
    12 moved vertices;
    the summation-by-parts variant `Sbp` reaches 0-form Poisson of order
    4 at order 6 on both uniform layouts, with dual cochains as
    norm-weighted values instead (tables from `tools/generate_sbp_star.py`,
    study in `tools/studies/sbp-norm-star/`);
  - with the uniform layouts' fixed measures, symmetric blocks cannot be
    pointwise accurate to half the interior order (moment obstruction), so
    those layouts keep the symmetric truncation (first order at the walls);
  - on mapped grids only `Sbp` runs, on orthogonal maps (below).
- The `Sbp` high-order star applies its tensor product in one fused sweep
  over the full stencil: a 3D cell star touches 9^3 source cells in the
  interior at order 6 (Pam: 5^3), up to 15^3 near `UniformDual` corners.
  Measured on 24^3 cells (unoptimized build): its 3-form star applies 4-5x
  slower than Pam's and assembles 9-20x slower (579 and 770 entries per row
  at order 6). The factored form (one 1D sweep per axis, 3 x 9 points per
  cell) would cut both; assembly of the 3-form star is the costlier part.
- The `Sbp` 1-form Hodge Laplacian in 2D with nonzero essential or natural
  data on the walls converges at order 2 (1.9-2.4) at order 4 and 3 at
  order 6 (`SbpAccuracy.OneFormHodgeLaplacian`); the 0-form problems reach
  3 and 4. Fields whose wall terms vanish give 3 at both orders, which is
  what the step-1 study measured. Not understood yet. The cross-paired
  collocation study sees the same on maps with cross terms (max norm 2 and
  3, root mean square 2.4 and 3.5): the error is a layer of a few cells at
  the walls with the amplitude of the wall rows
  (`tools/studies/cross-paired-collocation/FINDINGS.md`, section 6.6).
- `Sbp` data on dual-hosted spaces are norm-weighted values. The Hodge
  Laplacian of an expression reduces its `star_value`,
  `star_derivative_value` and `codifferential_value` data that way, but
  `NaturalCondition::value` and `set_natural_values` still apply the de
  Rham map, so dual-hosted `Sbp` Dirichlet data go through
  `Form::set_boundary_values(region, omega, kind, options)` on the solution
  before the solve. Reading the space's scheme there would need the space
  to know its stars.
- `Sbp` has no material version. On mapped grids it runs on orthogonal
  analytic maps only, with the Lamé coefficients in its norms (domain and
  boundary stars, `star_reduction`, natural data); non-orthogonal maps throw
  (their off-diagonal metric would need a positivity check, see
  `docs/theory/hodge-star-constructions.md`). `Pam` and `Full` throw on
  every mapped geometry: with a varying metric weight their symmetric
  versions are second order (study of 2026-12-09: on a stretched periodic
  1D grid the exact non-symmetric form gives 4.0 and 6.0, its symmetric part
  and the `w^{1/2} D D w^{1/2}` split 2.0, the SBP form 4.0 and 6.0).
  The collocation star (`HodgeScheme::Collocation`) covers scalar and
  tensor materials and the non-orthogonal maps, periodic or with walls, with a
  cross pairing that gives the dual side cell integrals.
- `star_reduction` on mapped geometries runs only for the `Sbp` case on an
  orthogonal map; the other schemes (the star of the de Rham map of the
  Hodge dual) would work on any map but are not enabled there yet.
- The transpose of the sparse high-order star uses its assembled matrix
  (`LinearOperator`'s default); a matrix-free transpose kernel would avoid
  the assembly.
- `BoundaryHodgeStar` with the Galerkin, discrete geometric and
  metric-averaged schemes: the discrete geometric boundary 1-form star in
  3D uses the chord plane of each boundary face cell (`b = nu x (c - m)`),
  exact for uniform fields only on planar cells (second order on curved
  faces, measured); the boundary stars take no material (see below).
- Full tensor materials: the diagonal star cannot carry them (`TypeError`);
  piecewise-constant tensors average the matrices over a region, not their
  harmonic or layered combinations, and `CoefficientAverage` does not apply
  to them.

Done when: the limitations above are lifted or accepted.

## Material boundary star

`HodgeStar` takes a `Material` (scalar, diagonal or full tensor), and the
weighted codifferential, Hodge Laplacian and mass take a `MaterialSet`.
`BoundaryHodgeStar` has no material version yet: it needs the diamond
average on the codimension-1 boundary diamonds (a primal boundary cell times
its boundary dual cell, made of one part per boundary face), so weighted
natural data can be converted the same way as now.

Done when: `BoundaryHodgeStar::create` takes a `Material`, with the boundary
analogues of the identities in `test_material.cpp`. Materials on DMPlex
need `Geometry::pair_average` on simplicial diamonds.

## Learned forms and expressions

`plans/TODO-learned-expressions.md` plans learned (data-driven) components:
a pointwise map with trainable parameters, evaluated through libtorch or a
parametric C++ family, as a node of `Expr` graphs. Its output is a
coefficient of a Hodge star (the two-argument star `(c, x) -> star_c x` for
every scheme that takes a material, positive definite by construction), an
energy density of a functional, or a source term, with tangent, adjoint and
second-order products in the parameters and the inputs. libtorch is an
optional dependency in a target of its own. Training stays in the codes
built on the library. The plan also adds `Restriction`, the exact
restriction of cochains between nested grids, which training on
coarsened reference data needs. Its open questions are in its section N.

## Natural conditions on forms hosted on the dual complex

`NaturalCondition` gives tr ⋆u and tr ⋆du for forms hosted on the primal
complex, and tr u and tr δu for forms hosted on the dual complex. Prescribing
tr ⋆u or tr ⋆du of a form hosted on the dual complex means constraining the
boundary dofs of the primal-hosted ⋆u inside the codifferential, which is not
implemented yet (`with_natural` throws); solvers solve for v = ⋆u instead.
The diagonal star on the half cells also limits the data of δu on the dual
complex to L2 order 3/2 (max order 1); a boundary-corrected star would
restore order 2.

Done when: `with_natural` accepts `star_value` and `star_derivative_value`
on dual-hosted spaces, with the convergence tests of
`test_natural_conditions.cpp` extended to them.

## Rectilinear and mapped geometries

Curvilinear (mapped) geometries are in: `MappedGeometry`,
`stag::GridMappedGeometry`, `stag::AnalyticGeometry` (a smooth map) and
`stag::PolynomialGeometry` (CG coordinates of degree 1-5, with
`VertexGeometry` for degree 1), with measures, coordinates, all de Rham maps
and the interpolant integrated on the curved cells, shift-periodic seams,
reference-centre or barycentric dual vertices, Piola proxies, Python,
checkpoints (an analytic mesh reloads without its map as its interpolant of
degree `checkpoint_degree`, 2 by default), XDMF curvilinear meshes and
curved plots in `declib.post`; the Galerkin, discrete geometric and
metric-averaged stars on every map, with scalar, diagonal and full tensor
materials, their boundary stars on curved boundaries (`BoundaryHodgeStar`),
and the mixed form with a lumped-star Schur preconditioner as the
documented solver route (`examples/curvilinear_mixed_poisson`). The
extrusion interior product, the Lie derivative and the adjoint fiber term
run on the reference grid (reference measures, `J^{-1} X` for vector
velocities, flux over `det J` for fluxes), with pencil, block (multi-D
k-exact with MR-WENO) and directional (Dumbser-Käser) stencils;
`VelocityGradient` and the fourth-order face density of
`DensityWeightedVelocity` work on mapped grids, and the velocity
conversions read `GridMappedGeometry::grid_jacobian()` (sixth-order
differences of the map on `PolynomialGeometry`). Orthogonal analytic maps
take materials with the diagonal star (diamond averages weighted by
`det J`), diagonal tensors act along the grid lines in every star, the
diagonal star takes full tensors that are diagonal in the grid frame, CG
geometries are never orthogonal, the metric of orthogonal maps is used in
closed form, `AnalyticGeometry::separable` builds stretched rectilinear
grids with exact measures, saved vertex planes and rectilinear XDMF meshes,
and the `Sbp` high-order star runs on orthogonal maps with the Lamé
coefficients in its norms. High-order Galerkin stars on curvilinear grids
are the MGD stars above (orders 4 and 6 of the Galerkin star).

Decisions recorded from the curvilinear plan (Chris, 2026-12-07 to
2026-12-09): the Galerkin, discrete geometric and metric-averaged stars
(the barycentric star is dropped, not symmetric in general);
`VertexGeometry` is a degree-1 constructor of `PolynomialGeometry`; dual
vertices at images of reference centres (default) or physical
barycentres; the diagonal star throws on non-orthogonal grids and the
default scheme stays `Diagonal`; the Jacobian of an analytic map is
optional (sixth-order central difference otherwise); multilinear cells for
vertex grids in 3D; CG coordinates only (no DG), Gauss-Lobatto nodes from
degree 3; an analytic map checkpoints as its CG interpolant; `sparse_from`
defaults to `Primal`; embedded surfaces, multi-block grids and the cubed
sphere are out of scope for now; materials as functions of `x` or piecewise
constant per cell; block stencils (k-exact with MR-WENO as default, and
Dumbser-Käser) because dimension-split pencils miss cross terms in strongly
deformational flow, selectable on rectilinear grids too; orthogonal maps
are declared and checked (never detected), only analytic maps can be
orthogonal, tensor components act in the grid frame, and the high-order
stars target general orthogonal maps (Lamé coefficients varying across
axes).
Still to do on mapped geometries:

- high-order stars on maps that are not orthogonal with walls: the
  collocation star covers them (orders 4 and 6, wall rows 2 and 3), with
  tensor materials and a boundary star;
- materials on boundary Hodge stars (every scheme): `BoundaryHodgeStar`
  takes no material; on orthogonal maps the diagonal boundary star would
  average over the boundary diamonds like the domain star;
- less metric memory on orthogonal maps: the closed-form metric removes the
  solves, but the interior product tables still hold `n^2` entries of
  `J^{-1}` per point; storing `h_a` and `R` (only `h_a` on separable maps)
  needs a kernel layout per geometry kind;
- a separable mesh reloads like any analytic mesh (with its map, or as the
  degree-2 interpolant without it); its saved vertex planes would allow a
  separable reload with interpolated axis maps;
- block stencils (`Block` and `Directional`) with dual-hosted forms on
  grids with walls (cut cells) and irregular layouts (they throw
  `TypeError` for these); the corner overshoot of the block stencils (15
  to 17% of the jump in the 2D rotation and deformation, pencils 1-5%)
  with every candidate set and weight rule (`Block`, `Directional`,
  `Sector`; Jiang-Shu, Z, TENO; reconstruction study section 7b): the
  fixed-epsilon Z and TENO multi-resolution blocks are bounded but clip
  smooth extrema (L1 11-34% worse), and the limited linear blocks
  (Barth-Jespersen) are bounded but second order and more diffusive
  than the TVD pencils on Cartesian grids (section 7c), so a block rule that
  is both sharp and nearly bounded is open (a hierarchical TENO test that
  does not fall back to `q_1` at extrema, or a limited quadratic block);
- uniform states on vertex grids of irregular meshes: the reference
  densities of `rho = 1` are `|C|_phys / |C|_ref`, which jump with the
  jitter, and every upwind-biased reconstruction (upwind, limiters, WENO,
  TENO, blocks; `IndicatorSpace` cannot help) loses the uniform state by
  O(1) (densities 0.5 to 2.3 after one swirl period on a quarter-cell
  jittered grid; centered within 1%; reconstruction study section 7.4). A
  free-stream preserving variant would reconstruct the physical densities
  `alpha_C / |C|_phys` and multiply the face value by the physical flux
  cochain, which is exact for a uniform state when `X` is discretely
  divergence free; it changes what is reconstructed (physical instead of
  reference averages) and needs its own frozen linearization;
- the velocity gradient at walls of mapped (and rectilinear) grids: its
  largest error, from the one-sided differences of the proxy at the walls,
  converges at 1.5 to 1.7 on the annulus between 32 and 64 cells (1.8 on
  an identity-mapped box), second order in the interior;
- flux velocities on curved maps: the reference velocity divides each face
  flux by `det J` at the face centre, a second-order conversion that caps
  velocity orders 4 and 6 at second order asymptotically (vector velocities
  keep them); a higher-order conversion would deconvolve the reference flux
  density before dividing;
- precomputed device metric data: measures, de Rham maps and
  the three non-diagonal stars are computed on the host from
  batched map calls, which
  is enough while operators are assembled once; the CG nodes are
  replicated on every rank and should move to distributed, ghosted storage
  with it;
- XDMF subdivision of curved cells (`p^n` linear sub-cells per cell): the
  XDMF mesh now joins the vertices with straight edges; subdividing needs
  form data on the sub-cells, so it comes with `ProxyLocation::Nodes`
  (point values at the coordinate nodes), not implemented yet;
- with barycentric dual vertices, the interpolant and `ProxyReconstruction`
  still read dual-hosted values at the reference centres, and `declib.post`
  draws and measures reference-centre dual cells: an `O(h^2)` offset;
- an orthogonal analytic mesh reloaded without its map is not orthogonal
  (it becomes its CG interpolant, which is never orthogonal), so the
  diagonal star needs the map passed again.

`stag::RectilinearGeometry` (its own uniform spacing per axis, and a
`stag::AxisLayout` per bounded axis: uniform primal cells, uniform dual
cells, or the shifted layouts for high-order star closures) replaced
`UniformGeometry`, and every operator works on every layout,
including the high-order Hodge stars. Decisions recorded from the plan
(2026-12-06): the dual-uniform layout has `h = L / (N + 1)`, `3h/2` primal
cells at the walls with their dual vertex `h` from the wall, and `uniform`
is ignored on periodic axes; the measured rates needed no corrected star
entry for the off-centre boundary cells; the shifted layouts (Chris,
2026-12-07) replaced `Options::uniform` by `Options::layout` with no alias,
ship both `ShiftedDual` and `ShiftedBoth` with precomputed closure tables
(selection rule `error` for the free entries of the order-6 blocks), keep
truncation on the uniform layouts, store the layout in the existing
checkpoint attribute at format version 2, and keep `UniformPrimal` as the
default; the high-order stars use
symmetric truncation at walls and one sparse stencil per pair with its
exact inverse (`HodgeOptions::sparse_from`). Still to do:

- on uniform dual cells and on the shifted-both layout, upwind's Lie
  derivative of primal-hosted `k`-forms, `k >= 1`, keeps a bounded,
  non-shrinking error next to the walls (its piecewise constant density on
  the irregular primal cells), and WENO5 of
  dual-hosted 0-forms is second order there (the trace that splits the cut
  cells of `d alpha`); a higher-order trace or upwind cell value would lift
  both.

Mapped geometries keep the `Geometry` interface. Non-orthogonal ones need
the Galerkin, discrete geometric or metric-averaged star. With each the
Poisson problem converges at second order on curvilinear grids
(`test_galerkin_star.cpp`, `test_discrete_geometric_star.cpp`,
`test_metric_averaged_star.cpp`).

Done when: the items above are in.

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

`plans/TODO-extrusion-reconstructions.md` (complete, kept as the record)
compared non-oscillatory, high-resolution reconstructions for the
extrusion on pencil and block stencils, rectilinear and curvilinear
grids: the WENO family (Jiang–Shu, Z, Z+ weights, orders 3 to 7,
WENO-CU6), TENO5, TENO6, TENO8, WENO-AO(5,3) and CWENO-Z, the TVD, MP5 and
PPM limiters and the MP clip, THINC-BVD, the block rules and limiters, the
sixth-order product and the exact Jacobians. Its conclusions are in the
docs ("Choosing a reconstruction", "Defaults", "Removed reconstructions")
and in `tools/studies/extrusion-reconstructions/FINDINGS.md` section 9:
the family defaults to Z weights with the epsilon chosen per rule
(`EpsilonScale::Auto`), BVD after an order-5 rule on the domain-mean
epsilon throws, and the mapped weights, WENO-ZQ and the 1D multi-resolution
WENO, TENO7, the minmod and van Leer limiters and the Venkatakrishnan and
MLP block limiters were removed. Left open:

- Performance: one application of the Lie derivative costs nearly the
  same with every pencil rule (upwind 0.86-0.94 of WENO5, FINDINGS.md
  section 9.1), so most of it is outside the reconstruction (velocity
  averaging, the face loops, the exterior derivative): profile and speed
  up that part. Velocity order 6 (3-11 times WENO5), BVD (2.3-2.5 times)
  and the block stencils (multi-resolution 23 times in 3D, directional and
  sector 14-15 times in 2D) are the expensive options.
- BVD choices to confirm: the cell-wise boundary variation of Sun, Inaba
  and Xiao (2016) with one THINC steepness (no P_n T_m multi-stage
  selection of Deng et al. 2018); BVD runs only where the cells -3..3 are
  uniform and inside the domain, the rule's value stands elsewhere (walls,
  irregular cells), and rules that read three cells upwind (WENO7, TENO8)
  throw, as the neighbours' face values would need a fifth halo layer and
  a ninth pencil slot.
- Limiter choices to confirm: next to a wall that leaves one neighbour the
  TVD slope is the one-sided slope (linear extrapolation, as the remaining
  WENO3 candidate); MP5 and PPM fall back to WENO5 (Jiang–Shu, usable
  substencils) wherever their five cells are not all uniform and usable
  (walls, irregular cells), and the MP clip after the families is skipped
  there; PPM uses C = 1.25 of McCorquodale and Colella.
- Choices to confirm against the papers: CWENO-Z takes gamma_Hi = 0.75
  with parabolas 1:2:1 and beta_0 of the big stencil's polynomial; tau_8 of
  TENO8 is taken as tau_6 (|beta_big - (beta_up + beta_down + 4
  beta_cen)/6|) with the big stencil's indicator, and the default cutoffs
  of TENO6 and TENO8 are 1e-7 and 1e-8 (only TENO5's 1e-5 and the TENO-A
  constants were checked).
- TENO8 falls back to WENO7 next to walls, where its errors are small but
  its rates on coarse open boxes are erratic (3D k = 3: 6.9 then 1.0); on
  finer 1D grids the WENO7 fallback settles at i_X 3.9 and L_X 2.9 (WENO5:
  3 and 2), so these are pre-asymptotic (FINDINGS.md section 4.4).
- With the fixed epsilon the sensor of the adaptive TENO cutoff takes the
  papers' unscaled xi^2, so TENO-A is scale invariant only with the
  domain-mean epsilon.
- The local scale-invariant weights of Don, Li, Van Dao and Wang (2022)
  listed in the plan's D.1 are not in: their local scale needs the paper,
  and the obvious local analogue of the domain-mean epsilon
  (stencil-local squared differences) would grow with the jump at a
  discontinuity and switch the weights off there.

`plans/TODO-well-balanced-weno.md` (finished, kept as a record) added
well-balanced reconstructions: a reference (equilibrium) state whose
deviation the nonlinear rules reconstruct (`ReferenceState`, offset and
ratio forms, centered faces of order 2, 4 or 6 and supplied faces),
limiters that read the reference (`FaceBound::Positive`, bounded ratio
references; pencils and blocks), the geometric carrier for uniform states
on mapped grids, exact Jacobians and a one-pass kernel, the study in
`tools/studies/well-balanced-weno/` and the recommendations in the user
guide ("Choosing a reference"). Open:

- limiters with a reference on degrees below `n` and on forms with cut
  cells; supplied faces, the geometric carrier and Lie derivatives with a
  reference on forms with cut cells (dual-hosted `n`-forms with walls) or
  with the adjoint fiber term;
- partially dry cells (a shore inside a cell: the face rule keeps
  positivity and the lake at rest, not the sub-cell shoreline; the study's
  wet/dry momentum switch lives in its driver);
- moving equilibria (moving water, geostrophic balance), which involve the
  kinetic energy and potential vorticity operators, and references for the
  TRiSK operators (WENO `Q`, a reconstructed mass flux);
- a ratio reference with infinite bounds is not limited (unlike a plain
  mixing ratio, so the default keeps the rule's order); local ratio bounds
  see one neighbour at a wall, so a monotone reference ratio counts as an
  extremum next to it;
- the single kernel pass for ratio references (their composition costs 2.0
  times the plain apply; a fused path needs the carrier's face value in
  the kernel without the local ratio clip of the mixing ratio), and exact
  Jacobians through limiters that read a reference (the derivative of the
  active branch);
- the geometric carrier on block stencils is not measured; a moving
  (time-dependent) Euler test is not in the study; the study's runs predate
  the extrusion defaults of `EpsilonScale::Auto` and the Z weights ("WENO5"
  in `FINDINGS.md` is Jiang–Shu with the domain-mean epsilon);
- the multi-resolution weights of the block stencils are not scale
  invariant (`tau / (beta + eps)` has degree 2), so on blocks only the
  reference itself, not its ratio family, is exact; the centered
  reconstructions of order 4 and 6 run on pencils only (block stencils
  throw) and drop to the average of two cells within one or two cells of a
  wall (symmetric stencils only; no one-sided closure).

Other interior product items:

- With velocity order 4 the product u^b α̂_b is averaged to fourth order,
  which caps WENO5 at fourth order asymptotically for k ≥ 2; velocity order
  6 averages it to sixth order on pencils (done). Left: the sixth-order
  product on block stencils (from the degree-4 polynomial of level 2; plan
  step 7), near walls and irregular cells, where it falls back to the
  fourth-order one, and with face bounds, where it is off because clipping
  its terms near vacuum broke the mixing-ratio cell bounds (3D
  Limiter.HighVelocityOrdersKeepTheBounds; a bound-preserving way to limit
  terms that reach two cells away is open).
- The Lie derivative of a top-degree form, d i_X α, converges more slowly
  than i_X α on coarse grids, because it differences the WENO error.
  Investigate whether a different splitting helps.
- Exact Jacobians (`InteriorProduct::derivative_in_form`) cover the pencil
  and block rules, and face bounds and mixing ratios on every stencil (the
  active branch). Still Picard: face bounds with a reference state on
  blocks, the adjoint fiber term of
  `LieDerivative` (`fiber = Adjoint` with a nonlinear scheme), and the
  domain-mean epsilon, also the scale of Venkatakrishnan's block limiter
  (its derivative is a dense rank-one term, which a matrix-free Jacobian
  could add).

- `LieDerivative::vector_field_jacobian()` (the frozen derivative in the
  vector field, for Lie–Poisson brackets) is not defined with a density or
  on cut cells, and ignores the exterior values of its argument (the adjoint
  fiber term of `apply()` reads those of X on open grids). With a smooth
  upwind switch it differentiates the switch, so applied to X it differs
  from `apply()` where |X| is below the switch width; a variant with the
  switch value frozen would make it homogeneous.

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
  of full order would lift the consistency there. GEMINA-DEC's verification
  report measures the effect on an open box (`advection-inflow-2d`, the study
  AdvectionModelDEC ran before it moved there): from 64 to 128 cells a
  translated sine reaches L2 order 3.4 and L-infinity order 3 with WENO5 for
  1- and 2-forms (an O(h^3) error in the outflow strip), and about 2.8 in
  L-infinity with WENO3.
- `SkewLieDerivative` (the energy-conserving split form with SAT or strong
  inflow) supports only primal-hosted 0-forms on non-periodic grids. For
  k-forms whose cells extend along an axis, extrapolating the exterior
  values constantly along it keeps the summation-by-parts identity but is
  zeroth order locally, and a linear extrapolation makes the boundary form
  indefinite. A closure for them (a boundary-modified energy norm, or
  boundary-adapted centered stencils) is left.

- Scheme options (done): smooth upwind switches (`UpwindSwitch::Tanh`,
  `Algebraic`), the adjoint fiber term for covector-valued volume forms
  (`LieFiber::Adjoint`, which does no work on the velocity for every
  scheme), also on non-periodic grids for forms on the primal complex with
  second-order velocity interpolation, the density-weighted velocity
  F / rho_bar (`DensityWeightedVelocity`, `LieOptions::density`) with a
  second- or fourth-order face density (`LieOptions::density_order`), and
  the advected density (`LieOptions::advected_density`: rho is the form
  itself, with the Jacobian through rho_bar). Left: the adjoint fiber term
  on forms hosted on the dual complex of an open grid (the cut-cell closure
  of its transport term in the adjoint) and with velocity interpolation of
  order 4 or 6 there (the faces beyond the boundary would have to enter the
  adjoint, or the fiber term is inconsistent on the boundary cells); the
  fourth-order face density and the advected density for densities hosted
  on the dual complex of an open grid (cut cells); and the exact derivative
  of the WENO weights in the advected density.

- Bound-preserving limiters (done: `FaceBound::Positive`, `MixingRatio`
  with `RatioBounds::Local`, `Global`, `Relaxed`, and the fourth-order
  product correction of velocity orders 4 and 6 limited through the face's
  effective value). Left: a bar-state version (Kuzmin's
  monolithic convex limiting) paired with a graph viscosity would allow the
  full upwind CFL number instead of 1/((1 + c) kappa) of it. The limiter
  derivative (and that of a smooth switch with a limiter) is left out of the
  Jacobians. Mixing ratios of forms hosted on the dual complex of an open
  grid (cut cells) are not supported.

Done when: WENO5 measures fifth order for every degree in
`declib_interior_convergence` on grids up to 128 cells (64 in 3D).

## Operators on forms and multi-forms

- An operator from `NonlinearOperator::from_functions` without
  linearizations is solved by Jacobian-free Newton–Krylov with `PCNONE`. A
  stacked system of implicit Runge–Kutta stages could be preconditioned by
  the stage-diagonal blocks of a per-stage linearization; no helper builds
  that yet.
- The form methods of an operator on one-component multi-forms act on views,
  which carry no boundary data or exterior values; such operators that need
  them override the form methods too.
- `LinearOperator` and `MultiOperator` are one kind, but the free functions
  on `MultiOpPtr` (`transpose`, `block_diag`, `identity` of a
  `MultiFormSpace`, `apply_essential`) and the `MultiOpPtr` overloads of the
  problems remain beside the `OpPtr` ones; they could fold into the `OpPtr`
  versions once no caller needs the `MultiOpPtr` return type.
- `NonlinearOperator::jacobian` still returns a `MultiOpPtr`; with the merge
  it could return an `OpPtr` (a one-by-one block operator is a linear
  operator on forms already).

## Scalar nodes and composed functionals

- The TRiSK energy pairings and the cross pairing are not scalar leaves yet.
- `integral` takes scalar 0-forms and n-forms only; bundle-valued forms are
  integrated component by component by the caller.

## Value-wise operations

- Value-wise maps take the built-in functions only; a user functor on
  values (`PointwiseMap::create` with `on_values`) and Python callables on
  values are not offered yet.
- `layout_identity` checks sizes, not geometry: two spaces of equal sizes
  whose cells are numbered differently pass. A check that the cells
  correspond (the dual face of each primal edge) would need the stag
  layouts of both spaces.
- The fixed-weight operator of a bilinear transpose (`transpose_left(B)
  ->fix_right(w)`) assembles by coloring: its pattern comes from two
  operators of B at positive probes, and one application per color fills
  it. That is one application per color, not per column, but still several
  dozen applications for a wedge; wedges could assemble it directly from
  their stencils.
- `fiber_map`, like `layout_identity`, checks the numbers of cells, not
  that the two spaces number them alike.
- `frozen_apply`: operators it does not lower to a differentiable node (anything
  but the linearizations of an interior product, `vector_field_jacobian()`,
  and compositions, sums, scalings, transposes and pairing adjoints of them
  with operators that read no forms; and those with a reference state, a
  face bound or mixing ratio on blocks or exterior values in their
  coefficients) keep coefficients without a
  derivative. Its copy records live in a process-wide map keyed by the held
  form's address and are never removed.

## Boundary data in graphs

- Boundary data are differentiable inputs through the operators whose
  transposes carry the data parts (the exterior derivatives, the Hodge
  stars, the cup products, `TriskW` and `TriskQ`, the interior product and
  Lie derivatives on pencil stencils, the skew-symmetric Lie derivative and
  `impose_inflow`); the transport kernels on block stencils, with mixing
  ratios, reference states or face bounds refuse an exact derivative in
  data that depend on a leaf (see "Differentiable operators" below).
- The TRiSK closures (`TriskWallClosure`, `TriskOpenBoundary`) are graph
  nodes whose derivatives carry the data parts; they run node by node (not
  lowered to generated kernels).

## Safeguarded Anderson iteration

- The work vectors (two per difference kept, plus five) are allocated at
  every solve; a solver that runs once per time step would keep them.
- No restart and a fixed depth: PETSc's Anderson restarts on stagnation
  (`-snes_ngmres_restart_type difference`); the energy-conserving step of
  GEMINA-DEC did not need it, other maps may.
- A rejected mix keeps its differences in the history; dropping the oldest
  ones after a rejection is untried.

## Eigenvalue problems

- `EigenSolver` refactors `A - σB` when the target or an operator
  changes, and the primal route refactors at each of its (at most
  `max_attempts`) solves, since every `EPS` builds its own `ST`; sharing one
  factorization between them is untried.
- Without MUMPS the default factorization (PETSc's LU, redundant on several
  ranks) does not pivot and gathers the whole matrix on every rank: fine for
  tests, not for large problems (`-st_pc_factor_mat_solver_type
  superlu_dist` or an iterative `-st_ksp_type` with a tight tolerance are the
  alternatives).
- No Python access to the `EPS` (it would need slepc4py).
- Only the nearest eigenvalues to a target; spectrum slicing (all
  eigenvalues in an interval, `EPSKRYLOVSCHUR` with `-eps_interval`) and
  polynomial or nonlinear eigenproblems are not wrapped.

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
  hyperslabs instead of the DMDA `VecView`, bump `declib_format_version` to 3
  and keep reading versions 1 and 2 (both repeat the plane), in C++ and in
  `declib.post`. Done when: new files
  have no repeated plane and old files still load.

## Differentiable operators

`plans/TODO-differentiable-operators.md` (finished) planned first- and second-order
derivatives of every operator in tangent and adjoint mode, for the
adjoints, tangent linear models and Hessian-vector products of
GEMINA-DEC's time stepping. Derivative graphs (`tangent`, `adjoint`),
composed functionals, bilinear transposes, the exact first derivatives
of the reconstruction weights, the data parts of tangents and covectors
(natural boundary data, exterior values and essential data as inputs
through the exterior derivatives, the Hodge stars, the cup products, the
TRiSK operators and the transport kernels on pencil stencils with
`impose_inflow`, `essential_data`, `constrained_residual`), the report of exactness
(`DerivativeQuality`, `differentiability`, `derivative_quality`), the
`Piecewise` linearization kind, the derivative operators of
`ComposedOperator`, the checks `check_adjoint` and
`check_second_derivative` in the contract tests, second derivatives of
nonlinear operators, `NaryOperator`s (also from Python) and every
pointwise function, Hessian actions of functionals, Riesz
representatives, the frozen extrusion node (with `frozen_apply` of
interior-product linearizations lowered to it, and its derivative in the
side under smooth switches), the complete matrix-free derivative of the
interior product in the velocity (exact under smooth switches on pencils),
`TriskQ` and `MassFluxRatio` as graph nodes, the material coefficient
of the diagonal Hodge star as an input (`MaterialHodgeStar`,
`material_mass`), scalar parameters as leaves (`GlobalSpace`,
`component()`), and first and second
derivatives of the weights on pencil, block, directional and sector
stencils (every pair of the frozen extrusion node, of the interior product
and of Lie derivatives) are in the library, with gradient tests of
solved problems and time loops (`test_end_to_end_gradients.cpp`), a
worked inverse problem (`examples/inverse_coefficient`) and the cost
benchmark (`benchmarks/derivative_benchmark`, which found no partial
transpose that needs a direct kernel). Left:

- the transport kernels: the schemes that still refuse a derivative in
  the form (bounded ratio references, face bounds with an offset
  reference on blocks; face bounds on every stencil, with an offset
  reference on pencils, and mixing ratios on every stencil are done),
  second derivatives with an offset
  reference, the mixing ratio's derivatives with velocity order 6 and no
  face bound (more targets than the face's dual numbers hold), a faster
  kernel for those derivatives (one dual number of 30 entries over every
  target's densities; a two-stage chain through each target's face ratio
  and carrier value would be cheaper), and
  the derivative in the side of a smooth upwind switch on block stencils
  (their correction reads the switch at the face);
- the data parts that the transport kernels still keep out of their
  derivatives: exterior values on block stencils, with mixing ratios,
  reference states and face bounds, in the cut-cell interior derivative
  of `k < n` forms and the adjoint interior product, in the second
  derivatives of the interior product in pairs with the vector field, and
  in the lowering of linearizations to the frozen extrusion node;
- the derivative of an epsilon of `EpsilonScale::DomainMean` where its
  chain rule (Euler's relation, one epsilon per output) does not run:
  forms of degree below `n` (each target sums directions with their own
  epsilons; the kernel would need the output split per direction), block
  stencils, the MP clip, THINC-BVD, mixing ratios, reference states and
  the WENO5 fallback of MP5 and PPM;
- outputs in a `GlobalSpace` (a node that packs scalar expressions into a
  form of numbers, for equations of scalar unknowns such as Lagrange
  multipliers), and checkpoints of global forms; material coefficients as
  inputs of the other Hodge star schemes (Galerkin, discrete geometric,
  metric averaged, high order), of full tensors on the diagonal star, and
  on a coarser mesh than the star's;
- transposed solves that reuse the forward factorization on Kokkos
  matrices: PETSc 3.26's transposed triangular solves of a refactored
  `MATSEQAIJKOKKOS` factorization corrupt memory (the transposed factor's
  row offsets are not zeroed again), so `LinearSolver::solve_transpose`
  builds and factors the assembled transpose for Kokkos and nest types
  (twice the setup of an adjoint step); use `KSPSolveTranspose` again
  once PETSc fixes it;
- Newton for transport with TENO's sharp cutoff: its residual jumps where a
  stencil switches, so Picard, Jacobian-free Newton–Krylov and
  `JacobianMode::Piecewise` all stall at the size of the jumps in an
  implicit step (the smooth cutoff is differentiable); and the colored
  assembly of adjoint-graph Jacobians, 10–700 evaluations, could use the
  nodes' local second derivatives directly where a time loop needs them.

Solvers are not differentiated and a solve is not a graph node: a model
with a nested solve introduces an auxiliary variable and is written as a
larger coupled system (the plan's section I).
