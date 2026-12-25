# Plan: a stencil language and kernel compiler for composed operators

**Finished (2026-12-24).** Every step of section M is done, and section O
reports the audit that closed the plan. This file is kept as the record of
the design. What is left is in `TODO.md` ("Code generation").

This file is a plan, not documentation. It designs a domain-specific
language for structured-grid stencil computations in DecLib++ and the
compiler under it: expression graphs of forms and operators are lowered to
an intermediate representation of stencils, transformed (fusion, removal of
temporaries, hoisting, tiling, differentiation), and turned into kernels for
the device the library runs on. It says what exists, what a measurement of
today's cost shows, what related systems do and what to take from each, the
design, the order of work, and the decisions (section N: Chris answered
every question in his review of pull request #99 on 2026-12-17). The text
describes `main` as of 2026-12-17, before any step.
This file is kept when the work is done (Chris, 2026-12-13): it stays in
`plans/`, marked finished at the top, as the record of the design and its
decisions; the docs describe what was built, and work still left moves to
`TODO.md`.

Scope, as requested: a language in the spirit of UFL and TSFC, compiled
into an intermediate representation of loop nests and from there into
kernels for a specific device, which automates loop fusion, tiling and the
elimination of temporaries for `ComposedOperator`s, and which gives the
derivatives and adjoints of what it compiles (tangent, adjoint and
second-order kernels, the pieces of PDE-constrained optimization). Devito
and Bricks are related efforts. MLIR, LAPIS and XLA were assessed
(section C) and are not part of this plan: Chris dropped them in review, to
be explored later (`TODO.md`). Differentiation of expression graphs is in
the library already (`plans/TODO-differentiable-operators.md`, finished):
`tangent()` and `adjoint()` turn a graph into its derivative graphs.
Section H states how the two meet: this plan lowers and fuses the
derivative graphs it is given.

The end state (Chris, 2026-12-17, after the review): when this plan is
finished, every operator of DecLib++ and GEMINA-DEC is written through
this machinery. No hand-written kernels are left for the action,
derivatives, adjoints or assembly of an operator, and so every operator
is fully differentiable. The derivative gaps that `TODO.md` lists are
closed on the way, and an audit (step 8) checks all of it. Section F.1
lists what that adds to the steps.

Steps run one at a time on Chris's go.

Progress (section M):

- Before the steps: the baseline measurement (`tools/studies/stencil-dsl/`)
  and the three changes that need no compiler (pull request #172).
- Step 1, the representation and the first lowerings (pull request
  #173): `src/ir/` (`program.*`, `builder.hpp`, `lower.*`, `evaluate.*`), with
  `tests/test_ir.cpp` and `docs/developer/stencil-representation.rst`.
  Choices made there: operators lower through an internal virtual
  `lower(ir::NodeBuilder&)` on `LinearOperator` and `NonlinearOperator`;
  the program is built from the graph after fusion (fused chains lower
  from their tapes); coefficients of linear combinations other than
  plus or minus one are run-time scalars; the only region is the owned
  cells of a stratum (regions at walls come with the operators that need
  them, step 4); values of opaque nodes read what their operator stored
  outside the domain.
- Step 2 split into three pull requests (Chris, 2026-12-17): 2a the
  emitter, run-time compilation, the cache, `ComposedOptions` and
  `explain()`; 2b groups (inlining, halo analysis and splitting, hoisting,
  blocked row loops) and the benchmark acceptance of operator A (operator
  B needs the cup products, so its acceptance moves to step 4); 2c the
  ahead-of-time path. 2a: `src/ir/kernel_abi.hpp`, `emit.*`, `compile.*`,
  `tests/test_kernels.cpp`, the Python mirror (`evaluation=`,
  `explain()`). Choices made there: one kernel per lowered node until 2b
  groups them; the kernel interface is plain data (pointers, ghosted
  extents, the output's owned layout, boxes, scalars), so strides and
  slots are constants of the source and one kernel serves every grid
  size and rank; the cache key hashes the source with the compiler, flags
  and libraries; rank 0 compiles, ranks that do not see its file compile
  their own, and a failure on any rank turns the whole program back to
  node-by-node evaluation with the first failing rank's message; the
  default comes from the PETSc option `-declib_kernels` (`pernode` until
  step 5e, `compiled` since: N.6).
- 2b: `src/ir/group.*` (groups, halo analysis), the group kernels in
  `emit.*` and `compile.*` (kernel interface version 3: several outputs,
  the global element counts, the row tile), the storage of the composed
  operator's pool laid out per group, `ComposedOptions::row_tile`
  (C++ and Python), the diagonal `Inverse` lowered (`ir::lower_diagonal`),
  and `Kernels.GroupsInlineAcrossWallsAndSplitWhenTheHaloRunsOut`.
  Choices made there: groups are runs of consecutive lowered steps (an
  opaque node ends one; reordering is step 6); an inlined value beyond a
  wall is computed without branches from clamped loads and then selected
  to zero, so the kernel never leaves the ghosted arrays and matches the
  node-by-node evaluation; the halo check is wall-relative at walls (the
  guards cut the reads there), so bounded Laplacians fuse with one ghost
  layer as periodic ones do; a step that reads a member whose exterior
  values are data starts a new group; workspaces that keep every node's
  value for a linearization run the per-step kernels, which stay in the
  same translation unit. Left for later, with the measurement as the
  reason: coefficient structure (G.4: constants on uniform grids,
  one-dimensional factors) is not hoisted, because operator A is already
  within 1.12 times the generated-style kernel that hoists them (3D,
  128³, one thread; 1.17 in 2D; faster than it on four threads in 3D);
  each statement of a group is its own loop nest (G.7's shared nests),
  and row tiles change little on host (1x1, 8x8, 32x4, 128x2, 16x16 at
  128³ within noise), so the default stays one row; both go to the cost
  model of step 6. Operator B still has its wedge opaque (step 4).
  Numbers: `tools/studies/stencil-dsl/results-step2b.txt` and `FINDINGS.md`.
  Found on the way: the Python handles that keep operators alive did not
  forward the lowering, so graphs built in Python ran d and the stars
  node by node; `LinearOperator::lower` now lowers `forwarded()`.
- 2c (closes step 2): kernels linked ahead of time and a precompiled
  header. `emit.*` writes a body that goes into a namespace (kernel
  interface version 4: kernels take `const void*`), wrapped once for
  run-time compilation (C entry points `<kernel>_entry`) and once for
  linking (namespace `declib_linked_<hash>` with a static initializer
  calling `declib::register_linked_kernels`,
  `include/declib/core/linked_kernels.hpp`); `compile.*` collects into
  `$DECLIB_KERNEL_COLLECT` / `-declib_kernels_collect` (rank 0, before
  compiling, so collection works without a compiler), looks linked kernels
  up first, and builds `Kokkos_Core.hpp` as a precompiled header once per
  compiler and flags in the cache (`DECLIB_KERNEL_PCH=0` turns it off);
  `cmake/DecLibKernels.cmake` has `declib_add_kernels(<target> <dir>...)`,
  installed with the package; `-DDECLIB_KERNELS=<dir>` links collected
  kernels into the Python extension. Tests:
  `Kernels.CollectedKernelsAreFoundLinked`, `declib_package_kernels` (a
  separate project collects with a failing compiler, links, runs linked),
  `test_collected_kernels` in Python. Choices made there: the linked key
  hashes the body only (not the build), so one collection serves every
  grid size, rank count and build of the same library interface, and a
  changed operator just compiles at run time; I.1's "a tool runs the
  application's set-up" became a mode of the application itself (an
  environment variable or PETSc option), since running the set-up is what
  produces the operators; the precompiled header saves 1.3 to 5 s per
  program with GCC (2.3 instead of 3.6 s for a small program, 20 instead
  of 25 s for a large one) and costs about 7 s and 130 MB once per cache.
  Measured compile times: 2 to 25 s per program here, growing with the
  number of steps (each program holds the per-step kernels for
  linearizations and the group kernels); compiling the per-step kernels
  only when a linearization needs them is left to step 6.
- Step 3 split into three pull requests (Chris, 2026-12-17): 3a compiled
  derivatives (statement-level tangents and gather-form adjoints, the
  derivative nodes lowered, the derivative operators compiled); 3b
  generated COO assembly (linear operators including composed ones,
  bilinear operators with one argument frozen, Jacobians, transposes and
  the Jacobians of adjoint graphs, H.7); 3c the derivative benchmark with
  compiled columns and the documentation of step 3.
- 3a: `src/ir/derivative.*` (`tangent`, `shifted`, `tangent_statements`,
  `adjoint_statements`, `reads_fit`), two ops in the scalar DAG (`Guard`,
  printed `inside(w[sigma](p+o), e)`, and `StopGradient`), handled by the
  host evaluator (a guarded expression is not evaluated where its guard
  fails) and the emitter (condition only where the shift can leave the
  domain, branch-free select with clamped loads, as for inlined values);
  `Transposed::lower` (the adjoint statements of the operator's rows),
  an internal `NaryOperator::lower` with `LocalDerivative::lower` (the
  tangent or adjoint of the node's statements, rules Exact and
  Piecewise), `ir::lower_node` exposed with the n-ary case; the derivative
  operators (`tangent_operator`, `adjoint_operator`,
  `second_order_adjoint_operator`) built with the operator's options; and
  `apply_jacobian` / `apply_jacobian_transpose` (form and multi-form) of
  a compiled operator with an exact or active-branch rule applying the
  compiled tangent and adjoint operators (the sweeps stay for the
  approximate rule and for derivative operators that cannot be built).
  Tests: `IR.TangentAndAdjointStatementsMatchTheGraphDerivatives`,
  `IR.GuardsAndStopGradientsPrintAndEvaluate`,
  `Kernels.DerivativeOperatorsRunGeneratedKernels`,
  `test_compiled_derivatives` in Python. Choices made there: the adjoint is
  gathered per statement and read (one term per read of the input, the
  partial derivative evaluated at the reading point by shifting the
  tangent expression), so it needs no atomics and no second pass; a
  transpose of an operator that reads or writes natural data or exterior
  values stays opaque until the regions at walls (step 4), as do the
  sums with data that derivative graphs build on spaces with data cells;
  an adjoint whose reads (up to twice the forward reach) exceed the ghost
  layers stays opaque rather than splitting into stored partial
  derivatives (step 6 may revisit); the statement-level tangents of the
  pointwise maps follow the rules of the node-by-node derivatives
  (`pointwise_derivative`), so the two agree to round-off. On periodic
  grids every step of the tangent, adjoint and second-order adjoint of
  `⋆⁻¹d⋆d u + u³ + eᵘu` runs as a kernel.
- 3b: `src/ir/assemble.*` (`GeneratedJacobian`): the output's statements
  inlined along the lowered graph (values read beyond a wall guarded), the
  coefficient of each distinct read of the argument its tangent with the
  direction one there (`ir::tangent`), recorded as the program's matrix
  (`Program::set_fill`, `FillRow`/`FillTerm`, printed under `matrix:`);
  a generated `declib_fill` kernel (ABI 5, `DeclibFill`) writes the values
  per owned point, the terms of a row together; the global COO indices
  are built once on the host (periodic wrap, -1 outside a bounded domain)
  and the matrix is `MatSetPreallocationCOO` + `MatSetValuesCOO` in the
  requested type; transposes swap the indices; `assemble_into` of a
  matrix built this way reruns the fill only (the matrix carries the
  block's serial number). Every block goes through `ComposedJacobian`, so
  `as_linear`, `fix_left`/`fix_right`, Jacobians, the blocks of
  multi-form Jacobians and `as_multi_linear`, and the Jacobians of
  derivative graphs all take it, with the Exact or Piecewise rule (or
  Approximate when every node's derivative is exact, none dense and no
  node has its own rule). Measured: the Jacobian of `⋆⁻¹d⋆d u + u³ + eᵘu`
  on 512² periodic cells, one thread, 0.16 s with the products, 0.013 s
  generated (0.20 / 0.025 s from Python, `aijkokkos`). Tests:
  `Kernels.GeneratedAssemblyMatchesTheProducts` (1D-3D, periodic and
  bounded, both mappings in 2D; generated path asserted through
  `ir::generated_assemblies()`; refills), `test_compiled_assembly` in
  Python. Choices made there: one kernel per block assembles the whole
  block at once (no per-node matrices, no products), and duplicate
  columns (a periodic axis shorter than the stencil) are summed by PETSc's
  COO assembly; the Jacobian of an adjoint graph at walls stays on the
  products (its transposes of d on dual forms read natural data, step 4);
  a fill whose reads exceed the ghost layers stays on the products
  (step 6 may split it).
- 3c (closes step 3): `benchmarks/derivative_benchmark -evaluation
  pernode|compiled|both` (one row per evaluation, assembly also in ms,
  two graphs that lower completely: the Laplacian on 0-forms and
  `⋆⁻¹d⋆d u + u³ + eᵘu`); results in
  `tools/studies/stencil-dsl/results-step3c.txt` and FINDINGS.md, the
  table in the *Cost of derivatives* section. For `⋆⁻¹d⋆d u + u³ + eᵘu`
  on 128² (one thread): Jacobian products 2.9 / 2.7 ms node by node
  against 0.18 ms compiled, assembly 12.1 against 2.7 ms, the adjoint
  graph's Jacobian 23.3 against 6.9 ms; on 32³ 7.3 / 6.8 against 0.5 ms,
  33 against 7.8 ms. Graphs with nodes that do not lower yet (cups,
  interior products, the material star) gain only in their sweeps.
  Found while writing it: functional gradients and Hessian actions (in
  this step's scope) were not compiled; `ComposedFunctional::create`
  takes `ComposedOptions` (Python `evaluation=`), `apply_and_pullback`
  of a compiled operator evaluates, seeds and pulls back through the
  compiled adjoint operator, and the Hessian operators take the
  functional's options. Tests: `Kernels.FunctionalDerivativesRunCompiledOperators`,
  `test_compiled_functional`. Left to step 6: the compiled evaluation of
  that graph costs about twice its compiled tangent (not investigated).
- Step 4 split into five pull requests (Chris, 2026-12-18), one per
  kind, each with its generated assembly and derivatives: 4a walls and
  boundary data; 4b cup products (straight, adjoint, Whitney) and fiber
  products, with the acceptance of operator B; 4c the material star and
  the high-order stars applied forward with their wall closures; 4d the
  TRiSK linear and bilinear operators (R, W, Phi, kinetic energy, mass
  flux, density-weighted velocity); 4e scalar nodes as reductions.
- 4a: a second region, `Region::Kind::Outside` (the cells of the stratum
  in the rank's ghosted box outside the domain: the node's data part, in
  the ghosted local vector), printed `for p outside the domain`; a field
  whose step writes it reads `data` beyond the walls
  (`Field::written_outside`). `ir::adjoint_statements(..., outside)`
  adds the outside statements of a transpose (the same gather-form rows,
  every term guarded by the covector point it reads), so `Transposed`
  lowers for operators that read natural data and have their data
  transposes (d on dual forms at walls), and `(B^T)^T` lowers as B.
  `ir::lower_data_sum` lowers the sums with data of derivative graphs
  and their `DataCopy` derivatives (data parts summed outside; inputs
  that may carry exterior values keep them opaque: arguments, parameters
  that are not constants of the graph, opaque values), and the
  essential-boundary projection lowers as a diagonal mask. Host
  evaluator, emitter (kernel interface version 6: `DeclibOut::data` and
  its ghosted box; the outside loop clamps every read and checks both
  walls) and launcher (`Form::mark_covector_data(false)`: every copy of an
  outside cell holds its full sum, no fold). Groups never inline a value
  with a data part, and the assembly inlines owned statements only
  (matrices hold owned values). Tests:
  `IR.TransposesWriteTheirDataPartsOutsideTheDomain` (golden
  `transpose_walls_1d`), `Kernels.WallsAndBoundaryDataRunGeneratedKernels`,
  `Kernels.DerivativeOperatorsRunGeneratedKernels` and
  `Kernels.GeneratedAssemblyMatchesTheProducts` now with every step
  compiled and the generated path at walls too,
  `test_compiled_transposes_at_walls` in Python. Choices made there: the
  data part is written in gather form on every rank's ghost copies rather
  than scattered and folded, matching the owned statements; exterior
  values (a separate vector) get no statements, so the boundary-space
  nodes (`with_boundary_values`, `with_natural_values`, `impose_inflow`)
  stay opaque until the interior products that read them lower (step 5).
- 4b: `Wedge` lowers through its cup kernel (`CupKernel::lower`):
  `CupProduct` (both variants), `AdjointCup`, `WhitneyCup` and the fiber
  products, each row coefficient times a value of each argument in the
  kernel's order. A term range `[lo, hi]` that ends at a wall becomes a
  guard on the axes where it ends (`GuardSpec::axes`, printed
  `inside_x(...)`); the rows on extended boundary cells become outside
  statements with two guards (the other axes at the cell, the normal axis
  one cell inward). Their data part is written as faces
  (`ir::DataWrite`: each rank writes the outside cells it owns along the
  other axes, `ir::outside_box`, then the ghost copies and corners are
  completed as `set_boundary_values()` does, or the data are cleared when
  the kernel writes them only for arguments with data and none has any).
  Found on two ranks: in gather form every ghost copy needs neighbours
  beyond the ghost layers at rank corners, hence the owned box for faces.
  Operator B compiles with no node-by-node step, one group: 1.21 / 1.27
  (3D / 2D, one thread) and 1.40 / 1.07 (four threads) times the
  generated-style kernel, within the 1.5x acceptance
  (`tools/studies/stencil-dsl/results-step4b.txt`, FINDINGS). Tests:
  `IR.CupProductsMatchTheNodeByNodeEvaluation`,
  `Kernels.CupProductsRunGeneratedKernels` (with B's derivative
  operators and generated Jacobian assembly), `test_compiled_cup_products_at_walls`;
  the tests that used the wedge as their opaque node use a test operator
  with no lowering, and the golden `mixed_1d` now shows the lowered cup.
  Left: derivatives of cups that read or write natural data stay node by
  node (`LocalDerivative::lower` refuses data), and the frozen-argument
  wedges as linear nodes (`FixedArgument`, from a wedge's `fix_left()`
  or `fix_right()`) are not lowered.
- 4c: tables (`ir::Table`, the "table" fields of E.1): `width` values per
  global element index along one axis (wrapped on periodic axes, zero
  beyond the ends elsewhere), read as `T0[slot](p+x)`; constants for the
  derivatives, shifted with their expressions; kernel interface version 7
  (`DeclibArgs::tables`, copied to the device once per compiled program).
  The high-order star applied forward (`Pam`, `Full`, `Sbp` with the
  closures of bounded and shifted axes) lowers through
  `HighOrderStar::lower`: the tensor-product sum with the per-axis factors
  as tables, each term guarded where it reaches beyond a wall (weight zero
  there, and the measures may be zero). `MaterialHodgeStar` and
  `material_mass` lower on rectilinear geometries: the base star's rows
  times the averaged weight written from the coefficient's samples (per
  axis the points of the pair's cell or of its two half cells, their
  quadrature weights and interpolation coordinates as tables, the half
  cells beyond a wall guarded; tensor products for the point, arithmetic,
  harmonic and layered averages, reciprocals), so the derivatives in the
  coefficient come from the statements. Left opaque: the Sbp star of a
  mapped geometry (assembled), the material star on mapped geometries
  (each sample carries the map's volume factor, not separable; a
  per-sample coefficient field would do it), the Krylov inverses (step 7).
  The compiled material star does not check that the coefficient is
  positive (the node-by-node one throws). Its adjoint in the coefficient
  stays the node's own (`NaryOperator::lowers_adjoint`): the gather form
  recomputed each pair's weight gradient per sample and measured 2.5x
  slower. Measured (`results-step4c.txt`, FINDINGS): the high-order star
  evaluates 3x faster compiled, the cups 12-17x, the material star 1.4x.
  Tests: `IR.HighOrderStarsMatchTheNodeByNodeEvaluation`,
  `IR.MaterialStarsMatchTheNodeByNodeEvaluation`,
  `Kernels.HighOrderStarsRunGeneratedKernels`,
  `Kernels.MaterialStarsRunGeneratedKernels`,
  `test_compiled_high_order_and_material_stars`; the derivative benchmark
  has a high-order star row.
- 4d: matrix rows (`ir::MatrixStencil`, `src/ir/matrix.*`): a host-assembled
  matrix between DMStag layouts becomes one row per stratum and component,
  each entry matched to the nearest ghosted copy of its column (periodic
  columns unwrapped), the terms the union over the ranks; a weight that is
  the same on every row of its stratum is a constant, the others are read
  from coefficient fields (at most eight components each, ghosted for the
  gather-form adjoints); terms with an offset are guarded. `TriskR`,
  `TriskW` (not with slot columns, which read natural data), `TriskPhi`
  (Phi times the pairing signs), `KineticEnergy` (1/2 Phi(s u star u) with
  the star's statements inlined by `ir::shifted`) and `MassFlux` (he star u
  with a diagonal star, he the rows of Phi^T (h/|c|)) lower, rectilinear or
  mapped, periodic or with walls. `DensityWeightedVelocity` lowers with the
  face density of order 2 on periodic grids (F (i_E 1) / (i_E rho), the
  rows of the centered interior product). Left opaque: Hollingsworth and
  Custom kinetic energies (sums over mapped velocities), the mass flux
  with a non-diagonal star (needs the star's transpose), W's slot columns,
  the density-weighted velocity with walls (exterior values, step 5) or of
  order 4. A fully inlined W F(h0, u) reads h0 two cells away, beyond one
  ghost layer, so its Jacobian is assembled as the product (each factor
  by a generated kernel). Tests: `IR.TriskOperatorsMatchTheNodeByNodeEvaluation`,
  `Kernels.TriskOperatorsRunGeneratedKernels`, `test_compiled_trisk_operators`;
  the derivative benchmark has TRiSK rows.
- 4e: reductions (`ir::Reduction`, `Step::reductions`): a run-time scalar
  that a step computes before its statements, the sum, maximum or minimum
  over the ranks of the values of its terms (expressions over the owned
  cells of a stratum), or an entry of a GlobalSpace form; printed
  `sK = sum over the ranks of ... for p in owned(f[s])`. Generated: one
  reduce kernel per step (`declib_reduce_<step>`, a Kokkos parallel
  reduction per term, argument `DeclibReduce`, declared only in programs
  that have one, so the interface version stays 7), then `MPI_Allreduce`;
  a step with reductions starts a group, and programs with reductions
  have no generated assembly. `ScalarScale` (`ScalarExpr * Expr`) lowers:
  pairs (the pairing's sign a constant per stratum), inner products (the
  mass's statements inlined), integrals, `sum_of`, `max_of`, `min_of`
  (all owned values are on the domain's cells; checked), GlobalSpace
  entries (up to 64 numbers), and the scalar arithmetic. Derivatives: the
  tangent of a sum is a sum of the terms' tangents (`ir::tangent` takes the
  tangents of run-time scalars); the adjoint of a scalar is a sum of the
  covector against the statements' derivatives in it, times the gather
  form of the terms (`ir::adjoint_statements` with a cotangent callback).
  Left node by node: derivatives of a maximum or minimum in its form (a
  point covector), of a node whose scaled form its scalar also reads
  (shared input field), adjoints in a GlobalSpace (not on the grid), and
  composed functionals' values (scalars). Measured (`results-step4e.txt`,
  FINDINGS): the scalings evaluate as fast as the node-by-node dot products
  (inner products 2.5x faster), the Jacobian-vector products 2-3.5x faster;
  the compiled tangent and adjoint operators compute the forward reductions
  again in every derivative node (sharing them is for step 6). Tests:
  `IR.ScalingsByReductionsMatchTheNodeByNodeEvaluation`, the golden
  program `reductions_1d`, `Kernels.ScalingsByReductionsRunGeneratedKernels`,
  `test_compiled_scalings`.
- Step 5 split into five pull requests by family (Chris, 2026-12-18):
  5a the pencil reconstructions (centered, upwind, the WENO family, TENO,
  adaptive order) and the domain-mean epsilon as a reduction; 5b the
  limiters, MP5, PPM, THINC-BVD, face bounds, mixing ratios and reference
  states; 5c block, directional and sector reconstructions through the loop
  node of E.3; 5d the frozen extrusion node, the Lie derivatives and their
  composites, the boundary data nodes (`with_boundary_values`,
  `with_natural_values`, `impose_inflow`, exterior values) and the
  extrusion at walls; 5e `TriskQ`, `MassFluxRatio` (closures as graph
  nodes first) and the measurements for N.6 (the default evaluation,
  decided at the end of step 5).
- 5a: a select in the scalar DAG (`Op::Select`, `select(c >= 0, a, b)`;
  its tangent is the select of the branches' tangents, piecewise). The
  extrusion lowers on periodic rectilinear pencils by instantiating the
  kernel's own templated reconstructions (`recon_side_*`,
  `recon_centered_high`) with a number type that builds the DAG (`LNum` in
  `src/stag/interior.cpp`, constants folded), so no scheme is restated;
  comparisons go through select helpers (`ad::below`, `ad::positive`,
  `ad::is_zero`). Face values: the plan's coefficients (velocities at the
  face times the product corrections) times the reconstructions of the
  densities; the sign switch is a select, tanh and algebraic switches a
  blend. The domain-mean epsilon is a sum reduction over each direction's
  neighbour pairs, so its chain rule is in the derivative statements.
  Generated kernels emit selects as branches, each value in the innermost
  branch its uses share (a first version recomputed shared values in each
  branch: adjoint kernels of 0.5 to 1 GB of source); comments in the
  generated source print at most 48 nodes of an expression (unnamed, the
  DAG printed as a tree: 0.3 to 0.7 GB). The gather adjoint reads twice the
  forward reach: five ghost layers for WENO-Z5 with sixth-order velocities
  and for TENO6 (else the adjoint step stays node by node). A derivative
  step over `ir::max_derivative_nodes` (150,000) stays the node's own: the
  3D adjoint in X of WENO-Z5 with sixth-order velocities is 570,000 nodes
  (over ten minutes to compile; 2D: 44,000 nodes, 36 s). Buffering the
  face values (G.2, step 6) is what makes it small. Still opaque
  (5b to 5d): blocks, limiters, MP5, PPM, THINC-BVD, bounds, ratios,
  references, mapped and irregular grids, walls, adaptive TENO cutoffs.
  Tests: `IR.ExtrusionsMatchTheNodeByNodeEvaluation` (25 schemes, 1D to
  3D, both orientations), `Kernels.ExtrusionsRunGeneratedKernels`
  (evaluation, tangents, adjoints, generated Jacobian assembly),
  `test_compiled_extrusions`. Measured (`results-step5a.txt`, FINDINGS):
  evaluation 7 to 120 times faster than node by node (WENO5-Z 16 -> 0.86
  ms, 2D N = 128), tangents 1 to 3 evaluations, Jacobian assembly 2 to 3.5
  times faster; the gather adjoints of WENO/TENO cost 15 to 36 evaluations
  (about as fast as node by node), the recomputation that buffering (G.2,
  step 6) removes.
- 5b split in two pull requests (the limiters first; face bounds, mixing
  ratios and reference states second, which change the product
  corrections' plan and read the carrier and the reference data).
- 5b, first part: the TVD limiters (MC, Koren, Superbee), MP5, PPM, the MP
  clip and THINC-BVD lower through the same kernel templates. Each
  comparison of the limiters selects every weight of its linear form and
  the value (`lf_select`, `if constexpr (lowering_v<Num>)` beside the
  kernels' branches, which stay as they were); minmod of 3 or 4 arguments
  is a chain of two-argument ones; the MP clip after a family member
  selects slot weights; THINC's ratios and the BVD choice are selects.
  MP5 and PPM nodes reported approximate derivatives, so their derivative
  graphs stayed node by node (fixed in the second part). Measured (`results-step5b.txt`): MC 13.6 -> 1.0 ms,
  MP5 14.3 -> 2.9 ms, PPM 15.1 -> 2.2 ms; the MC adjoint 60 -> 3 ms.
  Tests: the IR and kernel extrusion tests with ten more schemes,
  `test_compiled_limited_extrusions`.
- 5b split again (2026-12-18): face bounds and mixing ratios second,
  reference states third (they compose two passes and read the reference's
  face values, which `ReferenceFaces` recomputes when the reference
  changes).
- 5b, second part: `FaceBound::Positive` (the blend toward the upwind
  cell, the clip of the product correction, values within round-off of a
  bound snapped to it) and `MixingRatio` with every `RatioBounds` (the
  carrier a coefficient field, its face value bounded, the ratio interval
  over the cells with carrier, the clip of the face ratio and of the
  product correction as `mix_face` clips them, the carrier's domain-mean
  epsilon a second reduction). Infinite constants (the default global
  ratio bounds) are emitted as `__builtin_huge_val()`. MP5 and PPM: their
  node derivatives were approximate only because their WENO5 fallback
  next to walls and irregular cells reads the domain-mean epsilon, held
  fixed by the derivative; on periodic axes of regular cells the fallback
  never runs (`InteriorKernel::reads_epsilon()`), so they now report
  Piecewise there and their tangents, adjoints and Jacobian assembly
  compile (Chris asked, 2026-12-18; near walls with the walls in 5d).
  Tests: `IR.MixingRatioExtrusionsMatchTheNodeByNodeEvaluation`,
  `Kernels.MixingRatioExtrusionsRunGeneratedKernels`, bound cases in the
  extrusion tests, `test_compiled_bounded_extrusions`. Measured
  (`results-step5b.txt`, FINDINGS): evaluation 5 to 16 times faster
  (bounded WENO-Z5 14.9 -> 0.92 ms, mixing ratio 23.7 -> 4.2 ms),
  tangents 12 to 30 times, Jacobian assembly 4 to 21 times; the gather
  adjoints of these wide expressions cost 30 to 266 evaluations (buffering,
  step 6).
- 5b, third part: reference states. `InteriorKernel::lower_passes()` sums
  passes (`IxLowering`): the kernel on the deviation (the form less an
  offset reference, or less the ratio reference times the carrier, as
  coefficient fields), plus, where the kernel does not add the reference
  itself, the reference's centered transport or the face values times the
  transport of the carrier (ratio) or of the unit density (supplied
  offset), each pass with its own epsilon reduction. The reference's face
  values are computed in the statements (the centered reconstruction of the
  reference over that of its carrier or of the unit density, orders 2 to 6)
  or read from the supplied form, so they follow changes of the reference
  that `ReferenceFaces` would catch through the object state. Single-pass
  kernels: the offset bound (`bound_positive_ref` as selects) and the ratio
  reference's clip from the balanced base with the `K` terms of the plan.
  The nodes' derivatives in X with a reference state are approximate (and
  in the form with a bounded ratio reference): those derivative graphs stay
  node by node until the nodes get piecewise ones (needed for the audit,
  step 8); the derivatives in the form compile.
  Tests: `IR.ReferenceExtrusionsMatchTheNodeByNodeEvaluation` (12 cases, 1D
  to 3D), `Kernels.ReferenceExtrusionsRunGeneratedKernels`,
  `test_compiled_reference_extrusions`. Measured: an offset reference in
  one pass evaluates 14.7 -> 0.97 ms.
- 5c split (2026-12-19): the loop node with the unlimited block,
  directional and sector reconstructions first; limited blocks and the
  face bounds, mixing ratios and reference states on blocks second.
- 5c, first part: the loop node (`Op::Pack`, `Op::Dot`; matrix tables,
  `Program::add_matrix()`, so the kernel interface is unchanged). A dot
  folds over constants (unit-seed tangents fold to the table's
  coefficients), its tangent is the dot of the tangents, and a generated
  kernel writes the pack as a local array and the dot as a call of a
  non-inlined loop (inlined, GCC unrolled thousands of loops: a 2D
  directional WENO5 kernel built in over ten minutes instead of 18 s, for
  10% faster evaluation). The block reconstructions lower on periodic
  axes, where the blocks' shifts are constants: the coefficients are dots
  of the least-squares maps, the indicators dots of the indicator matrices
  over the coefficients, the multi-resolution (Jiang and Shu, Z, TENO) and
  directional weights expressions (the TENO cutoff and its smoothest
  candidate as selects), the face value and its derivatives along the
  product axes functionals of the coefficients. Tangents and generated
  Jacobian assembly compile; the gather-form adjoints of nonlinear block
  weights stay the node's own (`BilinearOperator::lowers_adjoint()`; 7.5
  MB of code for the 2D WENO-Z5 block adjoint), until buffering (G.2, step
  6; since 6c they compile with stored partials,
  `BilinearOperator::stores_adjoint_partials()`). The block nodes have no chain rule for the domain-mean epsilon, so
  with it their derivative graphs stay node by node (a node rule for the
  audit, step 8). Tests: `IR.DotsOfPacksPrintFoldDifferentiateAndEvaluate`,
  `IR.BlockExtrusionsMatchTheNodeByNodeEvaluation` (13 schemes, 1D to 3D),
  `Kernels.BlockExtrusionsRunGeneratedKernels`,
  `test_compiled_block_extrusions`. Measured (`results-step5c.txt`): block
  WENO5-Z evaluates 48 -> 9.5 ms, its tangent 152 -> 31 ms, its Jacobian
  assembly 1.25 times slower than the node's dual-number one (one tangent
  per column; step 6); directional WENO3 evaluates 58 -> 5.5 ms.
- 5c, second part: the limiters on blocks. Barth and Jespersen's limited
  linear block: least-squares slopes as a matrix table over the pack of
  the differences v_q - v_C, the limiter the minimum over the vertices of
  selections; its gather-form adjoint compiles
  (`InteriorKernel::weighted_blocks()` leaves it out). The face bound
  (`block_limit()`: the blend toward the sign-upwind density, the clip of
  the product correction; with an offset reference toward the upwind
  deviation carried to the face), the offset reference's face values, the
  scaled pass of two-pass references, and the mixing ratio (the carrier on
  the same blocks, the ratio interval of the pencil cells, the face
  ratio's clip and the correction's clips; also with a ratio reference).
  The face ratio's cancellation guard (the upwind ratio where the
  carrier's sum_m |lam_m v_m| exceeds 1e6 times its face value) needs the
  per-cell weights of the carrier's reconstruction: the lowering forms
  them from the face functionals applied to the least-squares maps and
  selects on their sum. Tests:
  `IR.LimitedBlockExtrusionsMatchTheNodeByNodeEvaluation`,
  `IR.BlockMixingRatioExtrusionsMatchTheNodeByNodeEvaluation`,
  `Kernels.LimitedBlockExtrusionsRunGeneratedKernels`,
  `test_compiled_limited_block_extrusions`. Measured
  (`results-step5c.txt`, second table): the bounded limited block
  evaluates 14.2 -> 2.2 ms, its adjoint 313 -> 24 ms; the bounded block
  WENO5-Z mixing ratio 96 -> 30 ms (three block reconstructions' worth:
  the carrier, alpha and the guard's per-cell weights), its tangent
  691 -> 49 ms; their generated Jacobian assembly 61 and 308 ms (the nodes
  assemble column by column).
- 5d split (2026-12-19): four pull requests, by family: the frozen
  extrusion node first; then the Lie derivatives and their composites;
  then the extrusion at walls (exterior values, wall closures); then the
  boundary data nodes (`with_boundary_values`, `with_natural_values`,
  `impose_inflow`).
- 5d, first part: the frozen extrusion node E(s, omega; w, beta; rho)
  (`FrozenExtrusion`, `MixingExtrusion`, `EpsilonChainExtrusion`) lowers
  through `InteriorKernel::lower_passes()` with the roles of its inputs
  apart (`IxLowerInputs`: the side and smooth switch from s, the velocity
  samples from w, the weights and the domain-mean epsilon from omega, the
  data beta; a mixing ratio's carrier as input 4). The limiters'
  coefficients come from s, omega and rho and multiply w and beta: the
  face bound on pencils and blocks reads the face values of omega and the
  correction of the side velocities, the mixing ratio its weights, ratio
  interval and clips. The transposes are the gather-form adjoints of the
  value in w and in beta. Kept the node's own: the transposes of weighted
  blocks, the adjoints of a mixing ratio in s, omega and rho (60 MB of
  code in 2D), the derivatives of the limiters' transposes (over 100 MB;
  new `NaryOperator::lowers_derivative()`). On periodic grids the nodes
  read and write no exterior values (`reads_data()`), so their derivatives
  lower; the layout identity and the diagonal of the pairing adjoint's
  signs lower too (`ir::lower_layout_identity()`), so `frozen_apply()` of
  an interior product's linearization, velocity Jacobian and pairing
  adjoint compiles with no opaque step. Tests:
  `IR.FrozenExtrusionNodesMatchTheNodeByNodeEvaluation`,
  `Kernels.FrozenExtrusionsRunGeneratedKernels`,
  `test_compiled_frozen_extrusions`. Measured (`results-step5d.txt`): the
  Picard graph of WENO5-Z evaluates 16.3 -> 0.90 ms, the bounded node
  16.5 -> 1.14 ms with its tangent 133 -> 3.1 ms; their gather adjoints
  about as fast as the node's (buffering, step 6); the generated Picard
  Jacobian 49 ms.
- 5d, second part: operators whose action is a graph lower as that graph
  inlined into one step (`ir::lower_subgraph()`: temporaries per node,
  parameters as coefficient fields, `ir::inline_values()` shared with the
  generated assembly), so `LocalDerivative` differentiates them as one
  expression. `LieDerivative` on periodic grids (every degree, momentum
  with the gradient and the adjoint fiber terms, vector 0-forms, mixing
  ratios, references of n-forms; not with a density-weighted velocity or
  the reference of a k-form, k < n, which `apply()` refreshes); the pieces
  that were opaque inside its graph lower too: d with its exterior values
  (none on periodic grids), `VelocityGradient` (`ir::MatrixStencil`), the
  gradient fiber term, the fiber contraction of the velocity Jacobian, the
  adjoint fiber term (the transpose in the velocity of the frozen
  extrusion). Linear composites lower through
  `LinearOperator::lower()`'s default: the `frozen_apply()` expansion of a
  `detail::Lowerable` operator in leaf mode (operators it cannot expand
  stay nodes of themselves, held forms become parameters), which covers
  `lie_derivative()` and `SkewLieDerivative`. `LieDerivative::reads_data()`
  and `SkewLieDerivative::reads_data()` are false on periodic grids.
  Tests: `IR.LieDerivativesMatchTheNodeByNodeEvaluation`,
  `Kernels.LieDerivativesRunGeneratedKernels`,
  `test_compiled_lie_derivatives`. Measured (`results-step5d.txt`, second
  table): the WENO-Z5 Lie derivative of a density evaluates 23.4 -> 2.0
  ms, of a 1-form 46.6 -> 5.5 ms (face values computed twice: buffering,
  step 6), the skew form 36.6 -> 0.45 ms; tangents about two evaluations,
  gather adjoints about as fast as the nodes'.
- 5d, fourth part (before the third, which needs it): exterior values
  as a part of every field. `ir::Access::exterior` reads a form's
  exterior values (`Program::read_exterior()`, the constant 0 for values
  whose step writes none: `may_have_exterior_values()`), and statements
  on `Region::Kind::Exterior` write them on every cell of the ghosted box,
  pointwise (reads at offset 0); the output keeps them when one of the
  forms it reads them from has some, or when they are nonzero without
  (`ir::exterior_write()`). Kernel ABI 8: `DeclibIn::e` (zeros for a form
  without them) and `DeclibOut::ext`. The gather adjoint transposes reads
  of exterior values at offset 0 into exterior statements of the
  covector, and pointwise statements on the natural data into its data
  part (`ir::adjoint_fits()`); `LocalDerivative` lowers nodes that read
  and write data. Lowered: `with_exterior_values`, `with_natural_values`
  and `with_boundary_values` with constant data (the natural data spread
  once into a form the program holds, `Program::add_held_form()`, written
  on the faces with the corners derived), `impose_inflow` and its
  Jacobian, the four linear pieces of their derivatives with their
  transposes (new `LinearOperator::lower_transpose()`), `lower_data_sum()`
  for any inputs. Kept node by node: `with_boundary_values` with an
  argument or a parameter as data (off the grid), transposes of natural
  data with derived corners, the SAT forcing. Tests:
  `IR.BoundaryDataNodesMatchTheNodeByNodeEvaluation`,
  `Kernels.BoundaryDataNodesRunGeneratedKernels`,
  `test_compiled_boundary_data_nodes`.
- 5d, third part: the extrusion at walls, for the pencil schemes on
  uniform primal cells with primal-hosted forms. Along each wall axis the
  faces fall into classes by what the kernel does there (along the
  pencil's axis the slots beyond the wall, along the others the product
  correction's order), a table holds each face's class, and a face's
  statement is a select chain over the tables whose branches are the
  kernel's code at a representative face (`InteriorKernel::lower_terms()`,
  class 0 the interior one, tested first). The velocity samples' order
  fallbacks are weight tables along each axis; with exterior values the
  top order reads inside and cut cells. Whether a form has exterior values
  is a run-time scalar of the program (`Program::exterior_flag()`, set at
  launch from the inputs, constant where the field decides it), which
  picks the velocity samples and multiplies the exterior reads, so
  tangents and adjoints differentiate the exterior values only where the
  form has them. The adjoint's exterior part at the boundary is in gather
  form over the owned forward points (`Region::Kind::ExteriorBoundary`,
  `guard_owned`), summed over the ranks after the kernel
  (`fold_exterior`); the domain-mean epsilon counts the full pairs (a
  table). Kept node by node at walls: forms hosted on the dual complex,
  blocks, the frozen extrusion node, mixing ratios, references, scaled and
  held densities, the Lie derivatives, mapped and irregular axes, and the
  derivatives of MP5 and PPM (approximate: the WENO5 fallback holds the
  domain-mean epsilon fixed; step 8). Tests:
  `IR.WallExtrusionsMatchTheNodeByNodeEvaluation`,
  `Kernels.WallExtrusionsRunGeneratedKernels`,
  `test_compiled_wall_extrusions`. Measured (`results-step5d.txt`, third
  table; walls on both axes): WENO5-Z evaluates 20.0 -> 2.5 ms (2.4 times
  the periodic kernel: class tables and the velocity weights read from
  tables, step 6), MC 13.3 -> 1.6 ms; tangents two to three evaluations,
  adjoints 5 to 8, the generated Jacobian 44 and 22 ms.
- 5e split (2026-12-19): three pull requests: `TriskQ` and
  `MassFluxRatio` with exact WENO derivatives; the TRiSK closures
  (`TriskWallClosure`, `TriskOpenBoundary`) as graph nodes, then lowered;
  the N.6 measurements and decision.
- 5e, first part: `TriskQ` (operator and node) and `MassFluxRatio`
  (operator and node, both parts) lower on periodic, channel and box grids
  with both mappings. Q's coefficients are W's rows split by the kind of
  each entry (row value, column value, their mean, a wall edge's boundary
  datum), so `Q(q) F` is a sum of matrix rows of `F` times shifted edge
  values; the edge values are computed in the kernel (centered, APVM with
  a select on `s > 0`, WENO with selects on the sign of the velocity and
  on flags of the pencil rows for the WENO5 -> WENO3 -> centered
  fallback). The ratio reads the edge depth as the rows of
  `Phi^T (h/|c|)` and six line cells on each side, the side picked by the
  incidence and the sign of the flux. The pencils and lines come from the
  operators' own local index lists (`MatrixStencil::create_local`). WENO
  values are written once over a number type (`ir::Num`) shared by the
  host code and the lowering. The nodes are now exact in `q` and `h` for
  WENO: `TriskQ::exact_jacobian_left()` and
  `MassFluxRatio::exact_mass_derivative()` differentiate the weights by
  forward mode (the upwind side fixed by the signs of other inputs). Kept
  node by node: the `LoopMean` wall rule, Q's slot columns on open faces,
  and the derivatives in an input another input also reads
  (`MassFluxRatio::node(h, F, F)`; step 6). Tests:
  `IR.TriskPvFluxMatchesTheNodeByNodeEvaluation`,
  `IR.TriskMassFluxRatioMatchesTheNodeByNodeEvaluation`,
  `Kernels.TriskPvFluxRunsGeneratedKernels`,
  `Kernels.TriskMassFluxRatioRunsGeneratedKernels`,
  `test_compiled_trisk_q_and_mass_flux_ratio`. Measured
  (`results-step5e.txt`): the APVM PV flux evaluates 6.8 -> 1.1 ms, WENO5
  3.3 -> 2.3 ms (the WENO edge value recomputed at each of W's columns:
  buffering, step 6), the WENO5 ratio 0.63 -> 0.60 ms; the generated
  Jacobians 100, 77 and 27 ms against 71, 20 and 8.6 s. The nodes' own
  tangents and adjoints are cheaper than the compiled ones at a fixed
  state (they keep their weights), which bears on N.6.
- 5e, second part: the TRiSK closures as graph nodes.
  `TriskWallClosure::wall_bernoulli_node()`, `radiation_bernoulli_node(g,
  H)`, `circulation_tendency_node()` and
  `TriskOpenBoundary::open_pv_node()`, `radiation_flux_node(g, H)` return
  their last input with the data the closure function writes. All five
  share one site table (`src/operators/data_sites.*`): each wall site is a
  constant plus terms `c a` or `c a b` over reads of owned values or data
  of the inputs, with an alternative where an upwind condition (a sum of
  reads) is negative. The derivatives, transposes (data parts included)
  and second derivatives come from the table; the flags that shape a
  derivative graph are reduced over ranks, since only some ranks hold wall
  sites. Exact except in the flux where a side is picked (piecewise). The
  circulation tendency node takes the velocity tendency as an input and
  returns it with the wall data, since a sum in a graph drops data. Kept
  node by node rather than lowered: a lowered site is a statement on an
  outside cell with a handful of reads, little to fuse and no ghost
  exchange saved; left for the step 8 audit. Tests:
  `TriskClosureNodes.WallClosureNodesMatchTheClosure`,
  `TriskClosureNodes.OpenBoundaryNodesMatchTheClosure`,
  `test_trisk_closure_nodes`.
- 5e, third part: the N.6 measurements. `derivative_benchmark -part
  startup` times the first result (build and one application), one
  application and the break-even count, node by node against compiled, for
  the 45 graphs of the operator and tendency tables, with an empty and a
  filled kernel cache (`results-step5e-n6.txt`, FINDINGS). Cold: 1.0 to
  7.4 s to the first compiled result, 1.4 to 42 s more for the tangent and
  adjoint, repaid after 54 to 712 evaluations for transport graphs and
  tendencies (thousands for cheap linear graphs). Warm: the compiled first
  result is at most the node-by-node one for 32 of 45 graphs and pays off
  within three evaluations except the TRiSK operators (their matrix
  stencils are rebuilt on the host at every graph build). Per application
  compiled is slower only for the cached WENO5 ratio and the derivatives of
  reduction-scaled graphs (step 6). The benchmark also gains the TRiSK
  shallow-water tendency. Decision (Chris, 2026-12-20): compiled by
  default, see N.6; CTest pins node-by-node evaluation for the C++ suites
  and pytest with `PETSC_OPTIONS=-declib_kernels pernode`.
  `DECLIB_TEST_KERNELS=compiled` (CMake) drops the pin; the weekly
  `CI (compiled kernels)` workflow runs the suites that way (Chris asked
  for it with step 6).
- Step 6 split into four pull requests (Chris, 2026-12-20): 6a the
  schedule (cost model, per-node overrides, groups past opaque nodes,
  per-node kernels compiled on demand); 6b rolling buffers for face
  values; 6c buffered adjoints; 6d tiling across kernels, shared loop
  nests, hoisted coefficient structure and the benchmark that closes the
  step.
- 6a: `ir::Schedule` (`Program::set_schedule`, by graph node) from
  `ComposedOptions::schedule` (`declib::Schedule::{Auto, Inline,
  Materialize}`, Python `schedule=`; the named nodes are kept out of the
  fused pointwise chains). `plan_groups` weighs, before a step joins a
  group, the inlined evaluations of each member it reads (one per distinct
  read per statement) against computing each value once and materializing
  it (`ir::expression_cost`: 1 per add, multiply, load or table entry, 4
  per division or square root, 8 per select, 16 per transcendental
  function, 2K per dot; `ir::materialize_cost` = 30 per value). An opaque
  step that reads none of a group's values no longer ends it
  (`Group::skipped`): it runs at its node, before the group's kernel. The
  per-node kernels (for the workspaces that keep every value) are a second
  translation unit, compiled on the first evaluation that needs them
  (`CompiledProgram::ensure_step_kernels()`); evaluation compiles the group
  kernels alone (EmitPart). `explain()` prints the cost model's account of
  each inlined value, the reason of each split with both costs, the
  skipped nodes and the state of the node kernels. Measured
  (`benchmarks/schedule_benchmark`, `results-step6a.txt`, FINDINGS): until
  now everything that fit the halo was inlined, and that was 1.4 to 4.4
  times slower than materializing for expensive values read at every
  neighbour (e^u in a Laplacian 7.3 -> 2.3 ms in 2D, 11.8 -> 2.7 ms in 3D;
  d of a WENO3 flux 16.1 -> 10.7 ms); the model's choice is within 3 % of
  the faster schedule in 17 of 18 rows (3D centered flux 14 % slower).
  With the per-node kernels compiled on demand the first compiled result
  takes 0.47 to 0.91 times as long cold (median 0.69; WENO5-Z interior
  product 1.67 -> 1.15 s, WENO5-Z shallow-water tendency 4.46 -> 2.72 s)
  and the tangent and adjoint operators 0.25 to 1.12 times (median 0.58);
  break-even after 82 instead of 123 evaluations for the WENO5-Z
  interior product, 99 instead of 177 for its tendency, 193 instead of
  358 for the TRiSK tendency (`results-step6a.txt`, second part). Not done: the TRiSK matrix stencils are already built once
  per operator (5e-3's warm start rebuilt the operators with each graph,
  which an application does not); buffering (choice 3 of G.2) is 6b.
- 6b: rolling buffers, choice 3 of G.2, on host backends.
  `ir::Schedule::Buffer` (`declib::Schedule::Buffer`, Python
  `"buffer"`) and the cost model's third option: `plan_groups(p,
  has_kernel, buffers)` buffers a member when computing it once per point
  into a buffer (`ir::buffer_overhead` = 1.1 times one evaluation per
  value, `ir::buffer_cost` = 2 per value, 1 per read) is cheaper than its
  inlined evaluations and no dearer than materializing
  (`Group::buffered`); device backends inline instead. A kernel with
  buffers runs its owned statements in one loop nest
  (`write_buffered_nest`): tiles of at least 32 rows (2D) or 8 rows x 16
  planes (3D) over the union of the statements' boxes, each buffer a box
  around the tile with a ring along the last axis filled one row or plane
  ahead (`plan_buffers` orders buffers read by buffers and widens their
  boxes), zero beyond walls as an inlined value, per-thread storage
  (`declib_buffer`, emitted only where used). Values inside a node:
  `Step::locals` and `Step::local_values` keep the temporaries of
  `ir::lower_subgraph` (the Lie derivative composites) and of TriskQ's
  edge values beside the inlined statements that every other consumer
  reads; `ir::buffered_locals` buffers those that pay. `explain()` lists
  each group's buffers and the account of each. Tests:
  `Kernels.BuffersMatchTheNodeByNodeEvaluation` (1D to 3D, periodic and
  walls, nested buffers), the schedule test and `test_compiled_schedule`
  updated (the cost model now buffers e^u inside the Laplacian on host).
  Measured (`results-step6b.txt`, FINDINGS): d of a centered flux in 3D
  5.3 -> 3.0 ms, of an upwind flux in 2D 7.6 -> 5.9 ms against the best
  schedule of 6a; the Lie derivative of a density 1.68 -> 0.98 ms, of a
  1-form 5.25 -> 2.11 ms (face values no longer computed once per
  component); the WENO5 PV flux 1.69 -> 0.38 ms. Left to 6c: buffers in
  the derivative graphs (gather adjoints), and sharing the forward values
  and reductions that the derivative nodes compute again; to 6d: one nest
  per kernel without buffers (G.7).
- 6c: buffered gather adjoints and shared forward work. `ir::GatherLocals`
  takes the partials of a statement in every read by one reverse sweep
  (`ir::gradient`, select branches differentiated apart, products and sums
  of masked adjoints kept finite where the untaken branch is infinite) and
  keeps partials times cotangent as temporaries (one local group per
  slot), which host kernels buffer or inline. Where the expanded adjoint
  reads beyond the ghost layers, passes `ir::max_derivative_nodes`, or the
  node asks for it (`BilinearOperator::stores_adjoint_partials()`: the
  interior product's weighted blocks, in place of its `lowers_adjoint()`
  override), `Step::stored` marks
  them and a kernel `declib_partials_<step>` computes them into storage
  before the gather. `LocalDerivative::lower` chains through a node's
  forward temporaries (tangent temporaries, zero ones pruned; adjoint:
  gather into the temporaries, then into the inputs), differentiates a
  slot that shares its field with another or a constant parameter through
  a stand-in (`ir::renamed`), and derivative graphs reuse the forward
  reductions (`CompiledProgram::share_reductions`). Tests:
  `Kernels.GatherAdjointsBufferOrStoreTheirPartials`,
  `IR.StoredPartialsMatchTheNodeByNodeAdjoint`,
  `Kernels.AdjointsOfUntakenBranchesStayFinite`; the test norm now
  propagates NaN. Measured (`results-step6c.txt`, FINDINGS): adjoints of
  WENO5-Z 33 -> 5.3 evaluations, mixing ratio 268 -> 3.2, MP5 30 -> 2.7,
  blocks 16 -> 8.6 (now compiled), `frozen_apply()` 65 -> 7.1, Lie
  derivative of a density 30 -> 4.3; PV flux tangents 7 to 12 -> 3 to 4
  evaluations. Slower: the mass-flux ratio adjoint 1.4 -> 2.6 ms (stored
  partials against the node's own adjoint). Left: walls' WENO-Z5 adjoint
  in the density (three ghosts), the frozen node's weighted-block
  transposes, mixing ratios' adjoints in their nonlinear inputs, the
  limiters' transposes (node by node; candidates for stored partials).
- 6d, which completes step 6: region splitting (G.6) and coefficient
  structure (G.4), and the loop-structure and tiling questions measured.
  On host backends a statement that reads wall tables or conditions of
  the walls gets a second body for its interior box (`write_kernel`,
  `interior_rows`, `Body::fix_tables`, `Body::deep_interior`): the
  tables' interior rows (the row of the longest run, when its entries are
  small whole numbers, so the code does not depend on the resolution) as
  constants, no conditions, no clamped loads; the box is found at launch
  (`declib_run`, `Body::wall_distance()`); statements with guards of
  ownership keep their conditions. Coefficients with one value per stratum
  and component (measures on uniform grids) are run-time scalars
  (`Program::set_uniform()`, found by `ir::compile`, set again when the
  coefficient's PETSc state changes, a launch refuses one no longer
  uniform). `pow(x, q)` with whole 2 <= |q| <= 4 is emitted as products.
  Tests: `Kernels.WallStatementsSplitOffAnInteriorBox`,
  `Kernels.UniformCoefficientsBecomeRunTimeScalars`. Measured
  (`results-step6d.txt`, FINDINGS): WENO5-Z with walls 1.21 -> 0.65 ms
  (1.15 times periodic, was 1.9), centered4 0.44 -> 0.086 ms, WENO5-Z
  0.64 -> 0.56 ms, Laplacian + u^3 + e^u u 0.28 -> 0.097 ms. Decided by
  measurement: one loop nest for the owned statements of a kernel without
  buffers (G.7) ran within a few percent of one nest per statement on one
  and four threads, so it is not done; tiling across kernels (G.8) is
  what the buffers of 6b do within the ghost layers, and a chain that
  materializes past them would need ghost layers as deep as the chain, so
  it stays a sequence of kernels; the block Jacobian assembly is faster
  generated than node by node now (161 against 179 ms), so it needs no
  column-wise assembly. Step 6 is complete; left from it in `TODO.md`:
  the mass-flux ratio adjoint (stored partials slower than the node's
  own), the adjoints and transposes listed under 6c.
- Step 7 runs as four pull requests (Chris, 2026-12-22): 7a
  `StencilOperator`; 7b the low-order metric stars as rows (Galerkin,
  discrete geometric, metric-averaged, boundary stars); 7c the high-order
  stars and pairings (MGD, collocation with its Chebyshev sweeps,
  cross-paired stars, cross pairings, the Krylov inverse through
  `LinearSolver`); 7d GEMINA-DEC's host-loop nodes, in GEMINA-DEC pull
  requests.
- 7a: `StencilOperator` (`include/declib/operators/stencil.hpp`) in C++
  and Python (`declib.stencil`, the decorator `dl.stencil_operator`). The
  Python form settled differently from the sketch of section J: a
  definition receives a `Stencil` and writes statements with
  `read(input, stratum, offset, component)`, `coefficient(...)`,
  `constant()` and `assign(stratum, value, component)`, its values
  `StencilValue`s with arithmetic, built-in functions, `min`, `max` and
  `select`; it is the internal `lower()` of a `NaryOperator`, replayed on
  each lowering (Python under the GIL). Reads are guarded (zero beyond a
  wall, also on a stratum with one plane fewer than the one assigned).
  The operator's own graph (a node that forwards to it, so that the graph
  does not hold it) gives the action, compiled or by the host evaluator
  (`ir::evaluate()`) when its graphs evaluate per node, never back
  through `apply()`; its `tangent_operator()`/`adjoint_operator()` in one
  input give `derivative()` (matrix-free both ways, assembled by
  `GeneratedJacobian` when compiled), and their tangents and adjoints the
  second derivatives. Linearity per input and together, dependence and
  piecewise inputs come from a degree analysis of the statements. Found
  on the way: the stored partials of a gather-form adjoint (6c) were read
  unguarded at walls where the expanded terms are guarded, which refused
  the 2D adjoint of a stencil whose partials reach two cells at walls;
  they are guarded the same way now. Tests: `StencilOperator.*`,
  `Contract.StencilOperatorNode`, `test_stencil_operator.py`. Not in the
  user language yet: natural data and exterior values, reductions,
  tables and the loop node.
- 7b: the sparse Galerkin, discrete geometric and metric-averaged stars
  applied forward lower as the rows of their assembled matrices
  (`ir::MatrixStencil`, the weights that vary as coefficient fields), and
  the MGD stars of orders 4 and 6 came along: their wall columns (natural
  data of dual forms) are entries with a global row and a local column,
  sent to the rank that owns the row (`MatrixStencil::OutsideEntry`) and
  read unguarded (`Term::data`). Found on the way: the gather-form data
  part of a transpose (Region::Kind::Outside) runs on every outside cell
  of the ghosted box, and a term that reaches its forward point along two
  axes (the MGD wall columns) then reads beyond the ghost layers from the
  far cells; such terms are now gathered over the owned forward points and
  the copies folded over the ranks (`DataWrite::fold`,
  `stag::detail::fold_outside()`), in the transposes of linear nodes and
  the adjoints of derivative nodes (the extrusion at walls has such
  terms). Tests: `IR.MetricStarsMatchTheNodeByNodeEvaluation`,
  `Kernels.MetricStarsRunGeneratedKernels`, `test_compiled_metric_stars`.
  Not done: the boundary stars (`BoundaryHodgeStar`) act on boundary
  spaces (a `DMShell`), which have no fields in the stencil
  representation, like `Trace`; they need boundary-space fields first.
- 7c (the MGD stars were done in 7b): the collocation star is a product
  of sparse factors, and its cross-paired form ends in a fixed number of
  Chebyshev sweeps, so it needs several steps with ghost exchanges
  between them, where a graph node lowers to exactly one. Decided: the
  operator returns a graph of its own (`LinearOperator::kernel_chain()`,
  also of the transpose) that a compiled graph runs in place of the node;
  fusion with the neighbours is given up, and step 8 can run the same
  chain in the star's own `apply()`. The factors are statements with
  one-dimensional tables, and kappa is a form held by the program, so no
  matrix is built (`src/operators/collocation_chain.cpp`). Values at wall
  points are stored as natural data, one layer beyond the wall. The
  closure rows are wider than the ghost layers: their terms are masked by
  their weights and guarded by the ghosted box (`guard_ghosted`), and
  where a rank has too few cells next to a wall there is no chain. The
  cross pairings of the MGD bases lower as rows, that of the collocation
  star is a chain; the MGD cross-paired star ends in a solve and stays
  opaque, as do the inverse stars (a `LinearSolver` solve with the
  generated matrix gives the same inverse). For speed, in every kernel at
  walls: outside statements visit the outside cells only, zero and
  repeated interior rows of tables are used in the interior box, a step
  that writes data starts from a cleared local vector without a ghost
  exchange, n-ary nodes share storage, and kernels with the same code are
  compiled once. Measured (`results-step7c.txt`, order 4, 1-forms, one
  thread): on periodic grids and in 2D with walls the chain takes 0.2 to
  1.1 times the matrices' time; in 3D with walls 1.2 to 2.6 times, so on
  host backends the matrices stay the default there (`-declib_chains
  always` runs the chain). A cold first call compiles for 1 to 45 s; a new
  resolution reuses the kernels. Tests:
  `IR.CollocationStarsMatchTheirChainsOfStencils`,
  `IR.CrossPairingsMatchTheirMatrices`,
  `Kernels.CollocationStarsRunChainsOfKernels`,
  `Kernels.CollocationStarsKeepTheirMatricesIn3DWithWalls`,
  `Kernels.InverseStarsAreSolvesOfTheGeneratedMatrices`,
  `test_compiled_collocation_stars`.
- 7d, the DecLib part: most of GEMINA-DEC's cell and face formulas are
  statements, but some iterate (the inversion of a general equation of
  state) or refine adaptively (the Gibbs–Duhem face quadrature). Those
  enter as calls: `PointFunction` is C++ code that the generated loops call
  at every point, with its first and second derivatives along directions,
  `Stencil::call()` its values in a statement (`Op::Call`, `Op::Entry`).
  Values, tangents, gather-form adjoints, second derivatives and assembly
  follow; a function that throws makes the evaluation throw on every rank
  after the loop; the functions run on the host only. A function is not
  called at points beyond a wall, and the outputs of one call are computed
  in one loop: steps that use the same call are moved together before the
  steps are grouped (`ir::gather_calls`), since a reader of one output at
  several points ends its group. Without it GEMINA-DEC's conservative
  mobility ran up to six times per cell.
  `stencil_math::where_defined()` states a domain of definition without
  making the derivatives piecewise. Tests:
  `StencilOperator.CallsAFunctionAtEachPoint`,
  `StencilOperator.FunctionsFailOnEveryRank`,
  `StencilOperator.FunctionsAreNotCalledBeyondWalls`,
  `StencilOperator.OutputsShareTheCallsOfAFunction`,
  `StencilOperator.OutputsReadAtSeveralPointsShareTheirCalls`,
  `StencilOperator.DomainsOfDefinitionKeepDerivativesExact`.
  Without compiled kernels (`-declib_kernels pernode`, or a function call on
  a device backend) the derivatives of a `StencilOperator` assembled by one
  application per column. The host evaluator now fills the same rows as the
  generated kernel (`GeneratedJacobian::build(..., kernels = false)`), which
  is also the fallback that step 8 needs for the assembly of the existing
  operators. Test: `StencilOperator.DerivativesAssembleFromTheStatements`.
  The products of node-by-node assembly build the matrix of a value's
  derivative once, not once per path to the argument (GEMINA-DEC's viscous
  bracket: from more than 15 minutes to a minute for its 38 Jacobians).
  Test: `Composed.JacobiansBuildTheMatrixOfASharedValueOnce`.
- Chris, 2026-12-22, on whether to move the other operators to
  `StencilOperator`: not as a rewrite; in step 8 their `apply()`,
  transposes and assembly run their own lowered statements and the
  hand-written kernels go, and the user language grows. Added to step 8
  of section M.
- Step 8 (Chris's go: 2026-12-23) in six parts, each a pull request:
  8a the plumbing with d and the diagonal and high-order stars, and the
  regular CI compiled; 8b the plumbing for operators of several arguments
  with the cup products; 8c the TRiSK operators; 8d the transport
  operators (`src/stag/interior.cpp`); 8e the mass-matrix and collocation
  stars, the pointwise maps and the growth of the user language; 8f the
  audit proper (lints, contract and coverage tests, the GEMINA-DEC
  differentiability rerun, the report).
- 8a: `LinearOperator::apply_statements()`, its transpose and
  `assemble_statements()` (`src/operators/own_statements.*`) run the
  program of one operator (`ir::lower_operator()`, one step, without a
  `ComposedOperator`, whose workspace and copies would cost more than a
  small kernel). `ExteriorDerivative`, `CovariantExteriorDerivative` and
  the diagonal and high-order `HodgeStar`s use it; the Kokkos loops of
  `StencilOp` (apply, transpose of the data part) and of `HighOrderStar`,
  and their assemblies, are deleted. `StencilOp::assemble()` stays for the
  incidence matrices of a topology, which has no form spaces, and is the
  independent reference of d in the tests; `StencilOp::apply_ghosted()` and
  its transpose (d on exterior values) stay until the Lie derivatives run
  by their statements (8d). Matrices come from the host evaluator, since
  the coefficients are fixed. The pointwise maps moved from 8a to 8e: they
  also act on forms of the boundary, which the representation has no
  fields for, so their loops could not go yet.
  Every operator now compiles a kernel on first use, so first compiles had
  to get shorter: kernels for the host no longer include Kokkos (the
  library runs their loops through function pointers in `DeclibArgs`,
  interface version 9), which takes the common operators from 1.2-2.2 s to
  0.2-0.7 s each at the same run time, needs no precompiled header, and
  works with a static Kokkos. `-O2` would halve that again, but its 2D
  kernels run 1.3 to 2 times slower, so `-O3` stays; the tests compile with
  `-O1` (`DECLIB_TEST_KERNEL_OPTIMIZATION`), the weekly cold run with
  `-O3`. Compiled kernels over the deleted loops, one core (Release):
  0.4-0.7 on 128^2 periodic and 0.4-1.0 on 32^3 with walls. The high-order
  stars, tensor products, hold their sums along the first axes in
  temporaries (forward and, with `lower_transpose()`, transposed), which
  makes the 3D ones 5 to 50 times faster than the deleted loops (24^3,
  orders 4 and 6) and their sources 10 to 40 times shorter.
  The CI runs the suites compiled in 8 jobs with the kernels of the last
  run, whose cache holds stripped libraries without their sources; the
  weekly run (`weekly.yml`) starts cold and also runs the suites node by
  node. Tests: `Kernels.OperatorsRunTheirOwnStatements`,
  `Topology.IncidenceIsTransposeOfD`.
- 8b: `BilinearOperator::apply_statements()`, its transposes and
  `assemble_statements()` run the program of one product
  (`ir::lower_call()`), its derivative nodes (tangent, gather-form
  adjoint) and a generated fill kernel; `with_fixed_argument()` makes the
  partial applications. `OwnStatements` takes operators of any number of
  arguments. `Wedge`, `AdjointCup` and `WhitneyCup` use it, and the Kokkos
  loops of `src/stag/cup.cpp` (value, both transposes, their data parts,
  assembly) are deleted. The adjoint cup writes natural data on the cells
  beyond the walls from reads beside them, whose adjoint the
  representation could not gather: new is the guard of a point outside the
  domain (`guard_outside`), and the adjoint of statements outside the
  domain at any offset. Over the deleted loops on one core (Release):
  values 0.05-0.3, transposes 0.05-0.5 (the adjoint cup of a 1-form and a
  0-form in 3D up to 2.5), assembly 0.1-0.8 for most products and 1.0-2.8
  for the smallest. Values, transposes and matrices of old and new agree
  to round-off in 2D and 3D, with walls and on 2 ranks. Test:
  `Kernels.ProductsRunTheirOwnStatements`.
- 8c: the TRiSK operators run their own statements, and their host loops
  and hand-written transposes are deleted. `TriskR`, `TriskW` and
  `TriskPhi` use the plumbing of 8a and 8b. The others are small graphs:
  `KineticEnergy` and `MassFlux` of Phi, the star and pointwise products;
  `TriskQ` of two nodes, the edge values (centered, APVM, WENO) and the
  flux on the stencil of W; `MassFluxRatio` of the reconstruction and the
  ratio. New for this: `StatementNode`, a node that is nothing but its
  `lower()` and gets its derivatives and matrices from it, and
  `graph_argument()`, the map or derivative of a graph in one argument.
  The representation needed: guards beyond a wall inside gathered
  adjoints; the natural data part of stored adjoints; matrices of programs
  with reductions that do not depend on the argument (the mean of q over a
  wall loop), reduced again at each fill; and a probe
  (`LinearOperator::assemble()`) where a node on the way is a solve (the
  inverse Galerkin star in the velocity).
  Old and new agree to 1e-9 in 201 comparisons of values, transposes and
  matrices (periodic, with walls, both grid mappings, every edge scheme
  and wall rule). Measured
  (one core, Release, medians of new time over old, 2D): on periodic grids
  values 0.3, actions of the derivatives 0.5, transposes 0.6, matrices
  0.01; at walls values 0.5, matrices 0.08, but actions 1.5 and transposes
  4.4, where the old code multiplied by assembled matrices. On 128 x 128
  cells with walls `TriskQ` takes 1.6 ms for 7.2; with q held its action on
  the flux takes 0.5 ms for 0.2 and the transpose 1.8 for 0.2; its
  derivatives in q take 1.6 ms for 2.9 and their transposes 4.8 for 2.2
  (`TODO.md`, section 2).
  Tests: `Kernels.TriskOperatorsRunTheirOwnStatements`, whose reference for
  the centered Q is a loop in the test; `Contract.TriskOperators` and the
  `Trisk*` suites as before.
- 8d: the transport operators run their own statements: `InteriorProduct`,
  its derivatives, transposes and matrices, the frozen extrusion node, and
  the Lie derivatives through them. All of them are derivatives of one
  scalar, Psi = <y, E(s, omega; w, beta; rho)> (the extrusion E of
  velocity w and form beta, with the upwind side from s, the weights from
  omega and the carrier rho): the value is its gradient in y, a transpose
  its gradient in w or beta, a derivative the chain through s, omega or rho
  (`src/operators/extrusion_statements.*`). So a derivative that the
  hand-written kernel lacked follows from the statements of the value, and
  these are new: the derivatives through an epsilon scaled by the domain
  mean for forms of every degree and with the MP clip, MP5 and PPM; those
  in the inflow data with reference states, mixing ratios and face bounds;
  second derivatives with exterior values; and on periodic blocks all that
  pencils have.
  At walls the statements of a face depend on its distance to the walls:
  faces with the same facts (which cells exist, whole or cut, and which
  weights) form a class, each built once at a representative face, and
  tables along the axes pick the class. Metric factors are coefficients.
  The hand-written kernel stays for block, directional and sector stencils
  on grids with walls or cut cells: a block has classes along every axis at
  once, and in 3D their product with the cells of a block gives statements
  too large to compile. It is on the audit's list with this reason. Its
  pencil half is deleted (about 2,800 lines).
  Where the first dual cell is a full cell, the one-sided velocity samples
  at a wall are longer than the stencil width. A read under
  `guard_clamped` may go past the ghost layers as far as the wall's rank
  has cells (`ir::reads_fit()`), and an adjoint gathers its stored partials
  from there through copies shifted towards the reader, stored in a second
  pass (`ir::relay_wide_reads()`, `ir::stored_passes()`). Many stored
  partials take several loops instead of one, since the compile time grows
  faster than the length of a loop (158 of them: 15 s instead of 45).
  The Jiang-Shu weights are written over the smoothest candidate's: with a
  scaled epsilon at its floor (a tracer that is zero or constant) the
  derivatives of the textbook form multiply an overflow by zero, which the
  hand-written reverse sweeps had avoided by their order of operations
  (`ExactJacobians.DensitiesThatDoNotVary`).
  The transport tests run hundreds of schemes, forms and grids, a kernel
  each, so the tests now compile with `-O0`, in a third of the time of
  `-O1`; the weekly cold run keeps `-O3`.
  Measured (one core, Release, 128 x 128 or 32^3
  cells; the old kernel against the new): the centered flux 15 ms against
  0.06, WENO5-Z 20 against 1.2 (with walls 1.5; in 3D 62 against 3.6, with
  walls 112 against 16), its derivative in the form 94 to 140 against 2.5 to
  4 (3D: 410 to 440 against 8 to 20), transposed 96 against 7. The least
  gain is in transposed derivatives with walls: 155 against 32 in 2D and, in
  3D with cut cells, slower: 350 against 450, since a third of so small a
  grid's cells per axis lie near a wall. The loops that store an adjoint's
  partials therefore have an interior box like the others (without it 1,100
  ms), and a loop body of more than 4,000 values is compiled with `-O1`,
  which measured the same (that kernel: 73 s instead of 400).
  Tests: `InteriorProduct.MatchesTheWrittenOutReconstructions` (formulas
  written out in the test), the contract and Taylor tests of every
  transport suite as before, `IR.WideStencilsAtWallsFitTheGhostLayers`, and
  `FrozenExtrusion.DomainMeanEpsilonOfEveryRuleAndDegree`,
  `DataParts.LimitedAndReferencedTransportTakesInflowData` for the new
  derivatives.
- 8e, second part: the operators built from others run their own
  statements: the contractions of Lie derivatives of bundle-valued forms
  with the gradient of the vector field (`FiberContraction`,
  `src/operators/derived.cpp`), value-wise maps of the fibre (`FiberMap`),
  the density-weighted velocity (`src/operators/density_velocity.cpp`, a
  graph of the face densities and the quotient), and the terms that a
  derivative adds from exterior values. The representation needed exterior
  statements that read beside their point; the owner of a boundary entry
  now gives its value to the copies on other ranks, so exterior values no
  longer depend on how the grid is divided. Checked against the deleted
  loops in 1D to 3D: equal to round-off, except the derivative of the
  density-weighted velocity in a density with exterior values on cut
  cells, which the old code had wrong; the new one passes finite
  differences (`DensityVelocityNode.*`). The Galerkin and collocation
  stars keep the paths of steps 7b and 7c: on their own they multiply by
  their assembled matrices, and compiled graphs run the generated rows or
  chains.
- 8f: the audit, reported in section O. New: the lint against hand-written
  loops (`cmake/check_host_loops.cmake`, `cmake/host-loop-allowlist.txt`),
  the list of contract tests by operator class
  (`cmake/check_operator_tests.cmake`, `cmake/operator-tests.txt`), and the
  check in the contract tests that an operator and its transpose run
  generated kernels (`check_statements()` in `tests/operator_contract.hpp`).
  They found, and this step closed: `SkewLieDerivative` and the pairing
  adjoint of `InteriorProduct` without a contract test;
  `ProxyReconstruction` and the straight mass-flux ratio without
  statements; and a velocity gradient on curved 3D grids whose generated
  rows took minutes to compile (it stays a matrix). The run over every
  GEMINA-DEC configuration and the stricter contract found more, all closed
  here: pairing signs, zero maps, the transposes of products
  (`transpose_left`, `transpose_right`) and the derivatives of
  `StencilOperator` and of composed operators ran node by node inside
  another graph; the derivative of the adjoint fiber term held the WENO
  weights; `TriskQ` and the mass-flux ratio had no second derivatives in
  every pair of inputs; `StencilOperator::is_linear_in` called an
  operator linear that has a part reading the other inputs only, so a graph
  that held those inputs passed for linear. Also fixed:
  `pairing_adjoint()` taken twice lost the sign of the pairings of
  odd forms in 2D, and transposes of operators that read exterior values did
  not write them inside a graph.
- Chris, 2026-12-17: by the end of the plan, assembly as well as
  evaluation is generated, for linear operators including composed ones,
  bilinear operators with one argument frozen, Jacobians and adjoints.
  Added to H.7, step 3 of section M and section K.
- Chris, 2026-12-17: by the end of the plan every operator of DecLib++
  and GEMINA-DEC goes through this machinery (no hand-written kernels),
  and so is fully differentiable, closing the derivative gaps of
  `TODO.md`; an audit at the end checks it. Added as section F.1, a
  revised step 7, a new step 8 (the audit, which now closes the plan),
  and revised decisions N.20 and N.23.

Contents

- A. The problem, measured
- B. What exists now
- C. Related systems and what to take from each
- D. The design in one picture
- E. The stencil representation
- F. Lowering the operators (F.1: nothing opaque at the end)
- G. Transformations
- H. Derivatives and adjoints
- I. Backend: generated Kokkos code
- J. Interfaces
- K. Tests
- L. Documentation
- M. Order of work
- N. Decisions
- O. The audit

---

## A. The problem, measured

A `ComposedOperator` evaluates its graph node by node: one kernel, one
intermediate form, one local-to-global copy and one ghost exchange per
node. Only chains of built-in pointwise operations are fused (section B).

`tools/studies/stencil-dsl/` measures this on two small operators and a
Jacobian action (`FINDINGS.md` there has the tables; one core / four cores
of a 2.1 GHz Xeon, OpenMP backend, 128³ cells; measured on 2026-12-10 and
again on `main` of 2026-12-17, with the same ratios):

| | kernels | `⋆⁻¹d⋆d u + u³` | `⋆⁻¹d⋆((1+u²) ∧ du)` | tangent of the first |
|---|---|---|---|---|
| composed operator today | 9 to 14 | 499 / 181 ms | 735 / 280 ms | 467 / 200 ms |
| one hand-written kernel in the library's style | 1 | 138 / 45 ms | 144 / 49 ms | 155 / 52 ms |
| the kernel a code generator would emit | 1 | 13 / 4.7 ms | 13 / 5.8 ms | 14 / 6.0 ms |
| ratio of the first row to the last | | 38× / 38× | 57× / 48× | 32× / 33× |

Three conclusions shape the design:

1. **Fusion alone is worth 3 to 6×, specialization another 8 to 11×.**
   The library's kernels interpret small tables on the device (the
   `StencilTerm` rows of d and ⋆, the `CupTerm` rows, the
   `FusedInstruction` tape, the run-time options of the extrusion kernel)
   under `Kokkos::MDRangePolicy`. A kernel whose expression is fixed at
   compile time, with one vectorized loop per grid row and the
   state-independent ratios of measures hoisted out of the loop, is an
   order of magnitude faster than a fused kernel that still interprets.
   So the answer is a compiler that **generates code**, not a richer
   interpreter: extending the `FusedKernel` tape to stencils would stay
   near the second row of the table.
2. **Derivatives fuse like values.** The Jacobian action as one generated
   kernel is 32 to 33× faster than the forward sweep over the graph. (The
   reverse sweep is already 2 to 5× faster than the forward one, because
   d and ⋆ transpose through their cached assembled matrices: today the
   matrix-free kernels are slower than a sparse matrix product.) Tangent,
   adjoint and second-order kernels belong in the same compiler.
3. **The generated kernel looks memory bound** on four cores. After the
   compiler exists, the next gains are in what is stored and in what order
   it is traversed (coefficient fields, blocking), which the representation
   must leave room for.

The measurement also found three changes that need no compiler
(`TODO.md`, "Kernel fusion and code generation"): row loops and hoisted
ratios in `StencilOp`, writing owned values directly, and the vector that
`Compose::apply` allocates on every application. They are in a small
pull request of their own, ahead of the steps (#172, N.14): `d u` went
from 106 to 17 ms on one core and the composed first operator from 499 to
159 ms, so the composed operator is now 12 to 13 times away from the
generated-style kernel instead of 38.

Downstream, GEMINA-DEC's models are expression graphs now
(`MetriplecticSystem::tendency_graph`): its brackets, functionals and
forcings give expressions, and its implicit integrators take their
linearizations from the graph. It is a C++ program configured from YAML
at run time, so the operators to compile are known only then (N.2, N.4).
What it still computes outside lowerable nodes are host loops wrapped as
graph nodes (its `cmake/host-loop-allowlist.txt`): the Gibbs–Duhem face
quadrature of the Lie–Poisson bracket, the face limiters, entropy sensors
and low-order substeps of the metric brackets, and the per-cell
equation-of-state kernels. They were kept by hand to wait for this
language; section F and step 7 say how they become statements (N.20).
Its time integrators are vector programs outside any graph (N.22).

## B. What exists now

- **The form language.** `Expr` (`include/declib/operators/composed.hpp`)
  is a typed, immutable DAG: arguments, parameters (forms by reference)
  and constants as leaves, among them scalars (forms of a `GlobalSpace`);
  `LinearOperator`, `BilinearOperator`, `NonlinearOperator` and
  `NaryOperator` applications, linear combinations, pointwise operations
  on densities and value-wise ones on any degree, layout identities and
  fiber maps as inner nodes. Boundary data are nodes too
  (`with_exterior_values`, `with_natural_values`,
  `with_essential_values`, `constrained_residual`, `impose_inflow`), and
  `frozen_apply` makes a node of a linear operator whose coefficients are
  expressions. Spaces are checked when a node is built.
  `ComposedOperator::create(outputs, arguments)` takes one or several
  outputs that may share nodes, finds the structure (linear, affine,
  bilinear, nonlinear), and provides the capability contract: action,
  Jacobian by a forward sweep, Jacobian transpose by a reverse sweep,
  assembly from the operator algebra. `ScalarExpr` and
  `ComposedFunctional` add scalar nodes (pairings, inner products,
  integrals, sums, maxima and minima of forms, and arithmetic on them)
  with gradients and Hessian actions.
- **Derivative graphs.** `tangent()` and `adjoint()` transform a graph
  into the graph of its tangent or adjoint with respect to any leaves, and
  a `ComposedOperator` keeps the operators built from them
  (`tangent_operator()`, `adjoint_operator()`,
  `second_order_adjoint_operator()`, the last one the tangent of the
  adjoint graph). The new nodes of a derivative graph are the derivative
  operators of the original nodes, evaluated at the point: the local
  Jacobian of a node applied to a direction, its transpose applied to a
  covector, the partial transposes of bilinear nodes (`transpose_left`,
  `transpose_right`), second derivatives, and for transport the frozen
  extrusion node `E(s, ω; w, β)`. `Linearization` selects the derivative
  (`Exact`, `Piecewise` for the active branch of a piecewise-smooth
  scheme, `Approximate` for each node's own rule, which is the Picard
  linearization of the solvers; `Frozen` as a rule of one node), and
  `DerivativeQuality` reports what a graph can give, per order. Tangents
  and covectors carry data parts, so natural boundary data, exterior
  values and essential data are differentiable inputs. The measured cost
  (`benchmarks/derivative_benchmark`, the *Cost of derivatives* section of
  the differentiation page): a tangent or an adjoint is 1 to 5
  evaluations, a second-order adjoint up to about 20, a Jacobian assembly
  a few to a few tens, and the Jacobian of an adjoint graph, assembled by
  coloring, 10 to 700.
- **Fused pointwise chains.** The `Fuser` in `src/operators/composed.cpp`
  replaces chains of built-in pointwise operations, value-wise operations
  and linear combinations by one `Fused` node: a `FusedKernel` runs a tape
  of at most 48 instructions over 16 registers and 8 leaves, interpreted
  per point, with forward-mode derivatives in the same functor. It has no
  offsets: a stencil ends a chain.
- **Pooled temporaries.** `Workspace` gives nodes whose values do not
  overlap in time the same form (liveness from the last use); the
  linearization pins the inputs that local derivatives read.
- **Kernels.** The device kernels are few: `StencilOp` (d and the diagonal
  star, `src/stag/stencil.cpp`), the banded high-order star
  (`hodge_high_order.cpp`), `CupKernel` (`cup.cpp`: the cup product, its
  pairing adjoint and the Whitney product, with transposed kernels),
  `InteriorKernel` (`interior.cpp`, about 8700 lines: the extrusion on
  pencil, block, directional and sector stencils with its reconstruction
  families, limiters, face bounds, mixing ratios and reference states, and
  its derivative kernels in the form, the velocity and the frozen point,
  to second order, carried by dual numbers), the coloured
  `GalerkinMassKernel` (opt in) and the pointwise kernels. Each is a
  generic functor configured by data. Everything else (Galerkin, MGD,
  discrete geometric, metric-averaged and collocation stars on either
  complex, cross pairings, boundary stars, the TRiSK operators) is
  assembled on the host and applied as a sparse matrix; `TriskQ`,
  `MassFluxRatio`, the TRiSK closures and `MaterialHodgeStar` also loop
  over vector entries on the host; inverse stars are Krylov, Chebyshev or
  tensor-product solves.
- **Layout.** A space is a `DMStag` compatible with the base one; the
  values of every stratum (axis mask) and fiber component of an element
  `(i, j, k)` are contiguous slots (`stag::detail::LocalLayout`, `Slots`).
  Kernels read ghosted local vectors (`Form::local_vec()`, refreshed when
  the global vector changed) and write a local vector that is copied to
  the global one.
- **Walls and data.** Non-periodic axes are `DM_BOUNDARY_GHOSTED`: reads
  outside the domain see zero or the natural boundary data a form
  carries on the extended dual boundary cells; products with trace values
  write such data; irregular wall layouts (`stag::AxisLayout`) and
  high-order closures use tables indexed by the distance to the wall.
  Essential conditions are constrained dofs handled by the solvers,
  `boundary_projection` and the essential-data nodes.
- **Transposes and the contract.** The contract asks for matrix-free
  transposes written as scatters with atomics and
  `DMLocalToGlobal(ADD_VALUES)`, for a declared quality of every
  derivative (`differentiability()`), for the active-branch derivative
  where there is one and for second derivatives in both modes
  (`AGENTS.md`). Each is written by hand per operator today.
- **Python operators** enter graphs through callback adapters: host code,
  opaque to any fusion.

## C. Related systems and what to take from each

| System | What it is | What to take | Why not adopt it whole |
|---|---|---|---|
| UFL, TSFC, GEM, loopy, PyOP2 (Firedrake) | A symbolic form language; a form compiler that lowers it through a tensor-algebra DAG (GEM) to loop nests (loopy) and C; a runtime that executes kernels over mesh entities, with halo exchanges inferred from access descriptors; kernels cached by form signature; `derivative()` and `adjoint()` as symbolic transformations, and pyadjoint on top | The layering (language, compiler, loop representation, target), symbolic differentiation before code generation, a scalar DAG between the language and the loops, signature-keyed kernel caches, exchanges inferred from what a kernel reads and writes | Finite element assembly over unstructured entities; no notion of strata with fixed offsets, so no stencil fusion; Python throughout |
| Devito | Finite differences written in SymPy, compiled through clusters and an iteration/expression tree to C with OpenMP, OpenACC and MPI; common-subexpression and cross-iteration redundancy elimination (CIRE), loop blocking, fission and fusion heuristics, halo-exchange placement; staggered functions; compiled and cached at run time | The pass list, CIRE as the model for "inline or keep in a small buffer", dropping redundant halo exchanges, giving all equations of a step to one operator | Its own data, decomposition and time loop instead of PETSc; no Kokkos target (CUDA is in the commercial edition); grid functions and derivative weights rather than cochains; adjoints are written by hand |
| PerforAD (Hückelheim et al., ICPP 2019) | Reverse-mode differentiation of stencil loops that keeps the stencil shape: the adjoint of a gather is rewritten from a scatter into a gather, with the loop split near the boundaries | The gather-form adjoint (section H.3) | A small research tool for single loops |
| Bricks (LBNL) | A data layout of small fixed-size blocks linked by an adjacency list, a code generator with vector folding, and ghost exchange without packing through memory mapping; up to 5× over tiled code for high-order and multi-stencil kernels | Keep the representation independent of the memory layout, so a blocked layout can be a later backend | The layout replaces PETSc's: values in DecLib++ live in `Vec`s laid out by `DMStag` |
| OPS (Reguly, Mudalige, Giles) | Structured multi-block loops with delayed execution: a chain of loops is tiled across loops at run time (2× on CloverLeaf, 3.5× on TeaLeaf, 1.7× on OpenSBLI) | Run-time tiling of a sequence of kernels that are not fused (section G.8) | An execution model for hand-written loop bodies |
| Halide | Image pipelines with the algorithm separated from the schedule (inline, compute at, store at, tile, vectorize), bounds inferred | The separation: what is computed is fixed by the graph; inlining, buffering and tiling are a schedule that can be printed and overridden | Dense image arrays, no staggering, no MPI |
| GT4Py, GridTools, DaCe | Weather and climate stencils in Python with C++ and data-flow backends; horizontal regions and sequential vertical sweeps | Regions as part of a stencil; sweeps along one axis as a later loop form (tensor-product solves, deconvolution sweeps) | Python front end with its own storage |
| xDSL and the MLIR `stencil` dialect (Open Earth Compiler; Bisbas et al., ASPLOS 2024) | A stencil dialect (`stencil.apply` over values with relative `stencil.access`, fields and temporaries with bounds), a decomposition dialect and an MPI dialect, shared by Devito, PSyclone and Flang front ends, lowered through MLIR to CPUs, CUDA GPUs and FPGAs | The shape of the representation: statements with relative accesses and bounds carried by the values. Not pursued in this plan (N.16) | Lives in xDSL (Python), not upstream MLIR; bounds fixed at compile time; no boundary conditions; its own memory and MPI; GPU through the MLIR `gpu` dialect, not Kokkos |
| LAPIS (Sandia) | An MLIR compiler from linalg-on-tensors (PyTorch front ends) through a Kokkos dialect to Kokkos C++ source, ahead of time or compiled and loaded at run time | Confirms the target: emit Kokkos C++ source and compile it with the application's toolchain. Not adopted (N.16) | Tensor and sparse linear algebra programs; nothing published on stencils, MPI or differentiation; brings LLVM as a dependency |
| XLA, JAX, StableHLO | A tensor compiler with fused element-wise kernels and automatic differentiation | Nothing in this plan (N.17); it could serve as an independent oracle for derivatives | Owns its buffers, specializes on array shapes (every rank has its own), CUDA first, a CPU backend not aimed at threaded stencil loops, no Kokkos or PETSc interoperation without workarounds (the JAX–PETSc hybrid JetSCI reports set-up and transfers dominating) |
| Enzyme, Clad | Differentiation of LLVM IR or C++ source; Clad differentiates Kokkos `parallel_for` in reverse mode with atomics | Not needed: the stencil representation is differentiated symbolically, which also gives gather-form adjoints | Reverse mode of generated loops would return scatters |

The domain here is narrower than any of these: fixed-offset stencils on
the strata of a `DMStag`, with the staggering, orientations, walls and
boundary data that DecLib++ already defines. A purpose-made compiler for
it is small (a scalar DAG with differentiation, a lowering per operator, a
few passes, one emitter) and keeps signs, layouts and boundary semantics
in one place. MLIR, LAPIS and XLA are left for a later exploration
(section I.3); nothing in the design depends on them.

## D. The design in one picture

```
Expr graph: forms, d, ⋆, ∧, i_X, pointwise;           the form language (exists)
its derivative graphs from tangent() and adjoint()      (exist)
   │  lower: every operator writes its rows; a          section F
   │  derivative node gets the tangent or adjoint       section H
   │  of its operator's rows
   ▼
stencil program: fields on strata, accesses with        section E
offsets, regions, a scalar expression DAG
   │  group, inline, hoist, share subexpressions,       section G
   │  halo analysis
   ▼
loop program: kernels (loop nests over boxes), ghost    section G
exchanges, opaque calls, temporaries; a schedule
   │  emit                                              section I
   ▼
Kokkos C++ source → shared object (compiled at run time or ahead of time)
reference and fallback: the node-by-node evaluation that exists
```

Two languages, not one:

- **The form language is `Expr`.** It is already the UFL of this library:
  users write exterior calculus, types are checked, graphs are shared and
  differentiated. It stays the interface for composed operators, with
  small additions (options, `explain()`).
- **The stencil language is new.** It is what operators are lowered to,
  and what a user writes to define an operator of their own (step 7).
  One definition in it yields the whole capability contract: action,
  tangent, adjoint, assembly and their transposes.

## E. The stencil representation

### E.1 Fields

A field is a set of values on strata: a form of a space (argument,
parameter, constant, intermediate, output), a `CellField` of the geometry
(measures, metric data, materials), or a table. It records its strata
(axis masks), fiber components, the role it plays (read, written,
tangent or adjoint of another field), whether it depends on the state,
and its **exterior rule**: what a read across a wall returns (zero,
natural boundary data, or values written by rows on the extended cells).

Coefficient fields carry a **structure**: constant, separable (a product
of one-dimensional factors, as the measures of a rectilinear grid), or a
full field (mapped geometries). The emitter stores and reads the smallest
form.

### E.2 Points and accesses

All strata of a `DMStag` share the element index `p = (i, j, k)`. A
*value* is (field, stratum, component); an *access* is a value at
`p + o` for a constant integer offset `o`. This is what `StencilTerm`
and `CupTerm` already encode. The mapping to memory (slots, strides) is a
separate *layout* object, so the representation does not depend on how a
`Vec` is ordered.

### E.3 Scalar expressions

A hash-consed DAG (structurally equal subexpressions are one node):
constants, run-time scalars (coefficients of linear combinations, scheme
parameters, the components of a `GlobalSpace` form), accesses, arithmetic, the functions of `PointwiseFunction`
and `PointwiseBinary`, integer powers, comparisons and `select`, table
lookups (`table[axis](i_a + o)`, and small tables indexed by a computed
wall class), and `stop_gradient` (section H.4). Sums over axes,
candidates and stencil points are unrolled when the operator is lowered;
bounded loops over large tables (the 729-point boxes of the block
reconstructions) are a loop node added when those are lowered (step 5c:
`Pack` and `Dot`, a row of a matrix table times a pack of values, emitted
as a local array and a loop).

### E.4 Statements

`value(p) = expression`, for `p` in a region. The statements of one
operator are simultaneous and each value is written once per region
(single assignment), so order never matters and dependence is read from
the accesses. An accumulating form (`+=` at `p + o`) exists only for the
scatter fallback of adjoints.

### E.5 Regions

A region is a box of element indices relative to the rank's owned box and
to the walls: the owned cells of a stratum (with the extra plane at the
high wall of the strata that do not extend along a non-periodic axis),
layers at a given distance from a wall, the extended dual boundary cells
of a side, and intersections. Today the same information is spread over
zero ghosts, the `active` masks of `CupTerm`, the `classify` branches of
the extrusion kernel and the closure tables. Making regions explicit lets
the compiler choose between a branch-free interior loop plus wall slabs
(hosts) and one predicated loop (devices).

### E.6 Programs

A program is the lowered graph: statements grouped by node, opaque calls
(section F), reductions (a global sum, minimum or maximum that feeds later
statements, as the scale of the WENO epsilon), and the list of inputs and
outputs. Every level prints to a stable text form: the key of the kernel
cache, the golden files of the tests, and what `explain()` shows.

The first operator of section A, lowered and fully inlined, with
`r1 = |dual face| / |edge|` and `r0 = |vertex| / |dual cell|` hoisted:

```
y[v](p) = r0[v](p) * sum_a ( r1[e_a](p)       * (u[v](p + e_a) - u[v](p))
                           - r1[e_a](p - e_a) * (u[v](p) - u[v](p - e_a)) )
          + u[v](p)^3                               for p in owned(v)
reads: u with halo 1 (one ghost exchange); no temporaries
```

## F. Lowering the operators

Every operator gets an internal `lower()` that writes its statements with
the builder, next to the code that defines its signs and tables today
(orientation signs stay in `orientation.hpp`). An operator that does not
implement it is **opaque**: its inputs are materialized as forms, it is
called through `apply()` as now, and it ends a fusion group.

| Operator | Lowering |
|---|---|
| `ExteriorDerivative`, `CovariantExteriorDerivative` with identity transport | Linear rows with coefficients ±1 per stratum and component (the rows of `exterior_derivative_stencil`) |
| Diagonal `HodgeStar` and its inverse, with scalar and diagonal materials | `sign * ratio * x`, the ratio a hoisted coefficient |
| `MaterialHodgeStar`, `material_mass` | The same row with the averaged weight `w(c)` as a subexpression of the coefficient input, so the derivative in the coefficient comes with it |
| `HodgeScheme::HighOrder` (`Pam`, `Full`, `Sbp`) applied forwards | Linear rows with per-axis coefficient tables and wall closures by distance class; the Krylov inverse stays opaque |
| Pointwise maps and binaries, value-wise maps, layout identities, fiber maps, linear combinations, `Fused` | The scalar DAG directly; replaces the `FusedKernel` tape inside compiled groups |
| `Wedge` with `CupProduct`, `AdjointCup` and `WhitneyCup`, `FiberProduct` | Bilinear rows; the `active` masks become regions; trace values become rows on extended cells |
| Boundary data nodes (`with_exterior_values`, `with_natural_values`, `with_essential_values`, `constrained_residual`, `impose_inflow`), `boundary_projection`, essential masks | Copies on a region: the identity on one set of cells, the data on another, zero elsewhere. They set the exterior rule (E.1) of the value they produce |
| `InteriorProduct` with `ExtrusionScheme` on pencils (centered, upwind, the WENO weights `JiangShu`, `Z`, `ZPlus` and CU6, TENO, adaptive order, the slope limiters, MP5, PPM, THINC-BVD; velocity orders 2 to 6 and the product corrections; face bounds, mixing ratios, reference states), `InteriorProductAdjoint`, the frozen extrusion node, `LieDerivative`, `SkewLieDerivative` and the Lie-derivative composites of `derived.hpp` | Nonlinear rows: the upwind switch is a `select` (or its smooth form), the reconstruction weights are shared subexpressions and the first candidates for buffering (section G.2), irregular wall layouts are tables, the domain-mean epsilon is a reduction. The frozen extrusion node is the same rows with the frozen point as separate inputs. The largest piece of work (step 5) |
| `TriskR`, `TriskW`, `TriskPhi`, `KineticEnergy`, `MassFlux`, `DensityWeightedVelocity` (2D) | Linear and bilinear rows with the kite and Thuburn weights as hoisted coefficient fields |
| `TriskQ`, `MassFluxRatio` | Rows on the entries of W with the upwind and WENO weights of `trisk_weno.hpp` as subexpressions (step 5, with the extrusion). The wall and open-boundary closures stay opaque (they are not graph nodes yet) |
| Block, directional and sector reconstructions | Nonlinear rows through the loop node of E.3 (step 5c): dots of the least-squares maps' and indicator matrices' rows (matrix tables) over packs of the block's densities and coefficients |
| Derivative nodes of derivative graphs: the local Jacobian of a node and its transpose, the partial transposes of bilinear nodes, second derivatives, `frozen_apply` of a lowered linearization | Not lowered by hand: the tangent, the gather-form adjoint or the tangent of the adjoint of the statements of the operator they differentiate (section H). Opaque when that operator is |
| Scalar nodes (`pair`, `inner`, `integral`, `sum_of`, `max_of`, `min_of` and their boundary versions with lowered operators) | Reductions (E.6) in the loop nest that computes their arguments; scalar leaves (`GlobalSpace`) are run-time scalars |

### F.1 Nothing opaque at the end

Chris, 2026-12-17: when the plan is finished, no operator of DecLib++ or
GEMINA-DEC has a hand-written kernel for its action, derivatives,
adjoints or assembly; every one lowers, and so every one is
differentiable through the statements (section H). The rows above that
say "opaque" are therefore stages, not end points:

| Opaque in the table above | Lowered in | How |
|---|---|---|
| Block, directional and sector reconstructions | Step 5 | The loop node of E.3 (a bounded loop over the stencil's cells with its least-squares and smoothness tables as coefficients), so the block kernels of `src/stag/interior.*` and `block_tables.*` become statements |
| `TriskQ` and `MassFluxRatio` wall and open-boundary closures, `TriskWallClosure`, `TriskOpenBoundary` | Step 5 | Graph nodes first (the composites that `TODO.md`, "Boundary data in graphs", describes), then rows on wall regions (E.5) |
| The Krylov inverse of the high-order star | Step 7 | A solve is not a kernel and not a graph node (the decision of the differentiability plan): the forward star lowers, and the inverse is a `LinearSolver` solve of the generated assembly, or an auxiliary variable of a coupled system where a graph needs it |
| Galerkin, MGD, discrete geometric, metric-averaged, collocation and cross-paired stars, cross pairings, boundary stars (N.23, revised) | Step 7 | Their matrices are stencils with per-cell coefficients on a structured grid: the cell mass matrices, metric stencils, `G`, `T`, `S~` and the cross matrices become rows whose coefficients are hoisted fields (computed once from the geometry), so action, transpose and assembly are generated (H.7). Factorizations and the Chebyshev solves of the collocation star stay solves: the fixed-degree Chebyshev iteration is a fixed number of statement sweeps, which lowers and differentiates like any other step |
| GEMINA-DEC's host-loop nodes (`cmake/host-loop-allowlist.txt` there: Gibbs–Duhem face quadrature, metric-bracket limiters, sensors and substeps, per-cell equation-of-state kernels) (N.20, revised) | Step 7 | `StencilOperator`s or lowered graphs, in GEMINA-DEC pull requests that are part of this plan, so the allowlist ends empty |

Kernels that do not compute an operator stay as they are: setting up a
grid or a geometry (measures, metric quadrature, the coefficient fields
that the rows read), PETSc and layout glue (copies, scatters, packing),
I/O and plotting. Step 8 keeps a list of them with the reason for each.

The derivative gaps of `TODO.md` ("Differentiable operators", "Interior
product refinements", "Boundary data in graphs", the TRiSK sections) are
closed by lowering the operators that have them, since the tangent and
adjoint come from the statements:

- the transport schemes that still refuse a derivative in the form
  (bounded ratio references, face bounds with an offset reference on
  blocks), second derivatives with an offset reference, the mixing ratio
  with velocity order 6 and no face bound, and the derivative in the side
  of a smooth switch on blocks (step 5);
- the data parts the transport kernels keep out of their derivatives
  (exterior values on blocks, with mixing ratios, reference states and
  face bounds, the cut-cell interior derivative of `k < n` forms, the
  adjoint interior product, second derivatives in pairs with the vector
  field, the lowering of linearizations to the frozen extrusion node)
  (step 5);
- the domain-mean epsilon where its chain rule does not run today (forms
  of degree below `n`, blocks, the MP clip, THINC-BVD, mixing ratios,
  reference states, the WENO5 fallback of MP5 and PPM): the epsilon is a
  reduction (E.6) and differentiates as one (step 5);
- `MassFluxRatio` and the WENO edge values of `TriskQ` on the
  reconstruction framework, with exact derivatives in the WENO weights
  and the held velocity of `TriskQ` as an input (step 5);
- `frozen_apply` of every linearization, not only those of the interior
  product (step 3 for what is lowered then, step 5 for the rest);
- outputs in a `GlobalSpace` and material coefficients as inputs of every
  Hodge star scheme, full tensors on the diagonal star included (steps 4
  and 7);
- the Lie-derivative items of "Interior product refinements" that leave
  terms out of Jacobians (`vector_field_jacobian()` freezing, the adjoint
  fiber term, smooth switches with limiters) (step 5).

"Fully differentiable" means exact or, for piecewise-smooth maps (limiters,
`min`, `max`, the sharp TENO cutoff), the active-branch derivative
(`DerivativeQuality::Piecewise`); `Approximate` remains only where a user
asks for a Picard rule (`Linearization::Approximate`, `Frozen`), which
N.10 keeps. Items of `TODO.md` that are new features rather than missing
derivatives (DMPlex, non-identity connections, new TRiSK coefficients)
are not part of this plan; whatever is built later is built on this
machinery.

Chris confirmed these three readings on 2026-12-17: inverses stay solves,
"fully differentiable" means exact or the active-branch derivative with
Picard rules on request, and new features are out of scope.
| Galerkin, MGD, discrete geometric, metric-averaged, collocation stars on either complex, cross pairings and boundary stars | Opaque (assembled matrices). The matrix-free `GalerkinMassKernel` and the factored collocation solves could be rewritten in the stencil language later, so they fuse (N.23) |
| `inverse()`, `LinearSolver`, `Trace` and boundary-space operators, `ProxyReconstruction`, `NaryOperator`s and Python callback operators written by users | Opaque. A user's operator fuses when it is written as a `StencilOperator` (step 7) |

Lowered operators keep their existing kernels: the node-by-node path stays
the reference (section K) and the fallback.

GEMINA-DEC's models are graphs of these nodes. What it still wraps as
opaque nodes around host loops (section A) has two shapes, and step 7 is
checked against both: face loops (a quadrature or a limiter that reads
the cells on both sides of a face and writes face values) are statements
with offsets; point kernels (an equation of state at every cell) are
scalar functions that the user gives once and the language evaluates on
values, tangents and second-order tangents. Rewriting them is
GEMINA-DEC's work, after step 7 (N.20).

## G. Transformations

### G.1 Groups

The lowerable nodes between opaque nodes form groups; each group becomes
one or a few kernels. A multi-output composed operator is compiled as a
whole, so outputs share subexpressions.

### G.2 Inline or keep: the schedule

When node B reads node A at several offsets there are three choices, as
in Halide's schedules and Devito's CIRE:

1. **Inline** A's expression at each offset. No temporary, more
   arithmetic. Right for linear stencils and cheap pointwise work: the
   chain `⋆⁻¹ d ⋆ d` becomes one seven-point row.
2. **Materialize** A as a form on the region B reads (today's behaviour,
   minus the local-to-global copies). Right for expensive values read at
   many offsets, and forced at opaque nodes, at outputs, and when the
   halo runs out (G.3).
3. **Buffer** A in a rolling buffer of a few rows or a tile, computed just
   ahead of its use. Right for expensive values read at few offsets, as a
   reconstructed face flux read by the two cells it separates.

The default comes from a cost model (operations of A times the number of
distinct offsets it is read at, against the memory traffic of a
temporary); the first implementation has choices 1 and 2, the buffer
comes with step 6. The schedule is printed by `explain()` and can be
overridden per node.

### G.3 Halo analysis

The radius of a group is the sum of the radii along its inlined and
recomputed chains. The compiler derives, per group, which inputs need
ghosts and how wide; intermediates inside a group are computed on the
owned box extended by what their readers need, from inputs with wider
halos, instead of being exchanged. One ghost exchange per argument
replaces one per intermediate. When the radius exceeds the topology's
`stencil_width`, the group is split and the value at the cut is
materialized and exchanged; `explain()` reports the width that would
avoid the split.

Recomputing in the ghost layer is only valid for ghosts that are copies of
cells owned elsewhere (periodic images, other ranks). Across a wall an
intermediate has its exterior rule (E.1): zero, data, or its own rows on
extended cells. The inliner applies that rule, by region, wherever an
access crosses a wall. This is the point where a fused kernel can silently
differ from the node-by-node result, so it is the centre of the tests
(section K).

### G.4 Hoisting and coefficient structure

Subexpressions that do not depend on the state (ratios of measures,
products of metric terms and materials, wall weights) are hoisted into
coefficient fields computed once per operator, with the structure of E.1:
a constant on a uniform grid away from walls, one-dimensional factors on a
rectilinear grid, a full field on a mapped grid. Hoisting trades memory
for arithmetic; a budget option bounds it.

### G.5 Sharing

Hash-consing shares subexpressions across statements, across the strata
and outputs computed in one loop nest, and between a value and its tangent
or adjoint when they are compiled together. No reassociation or
value-changing rewriting is done by default (N.7).

### G.6 Region splitting

Statements whose wall handling is a table lookup or a `select` are split
into an interior box, where every access is known to be inside, and wall
slabs. On device backends the predicated form is kept unless the split is
measured to pay.

### G.7 Loop structure

On host backends a kernel is a parallel loop over grid rows with a
vectorized inner loop along the first axis, strides and slots constant in
the generated code, extents read at run time (one compiled kernel serves
every rank and resolution). The statements of all strata and outputs of a
group that share a box run in one nest. In three dimensions the row loop
is blocked. On device backends a kernel is a flat range over the box.

### G.8 Tiling across kernels

Materialized chains (choice 2 of G.2, or groups cut by opaque nodes) can
still be run tile by tile with the skewing that their offsets require, as
OPS does at run time, so intermediates stay in cache. This needs kernels
that accept sub-boxes, which the generated ones do.

### G.9 Left out

Tiling in time (time integration lives in user libraries; a multi-step
update written as one multi-output graph is fused like any other, and
time steppers as parts of graphs are a later exploration, N.22), data
layouts other than `DMStag`'s (the representation allows them; N.15),
overlapping communication with computation, and sequential sweep loops
(noted in C for later).

## H. Derivatives and adjoints

### H.1 What exists and what this plan adds

Differentiation of graphs is in the library (section B): `tangent()` and
`adjoint()` return graphs, with respect to arguments or parameters, and
second order is the tangent of the adjoint graph. Which derivative is
taken (`Linearization::Exact`, `Piecewise`, `Approximate`), what quality
it has and how data parts travel are settled there; nothing of it is
decided again here (N.9). Solvers are not differentiated and a solve is
not a node: a model with a nested solve is written as a larger coupled
system. Time stepping lives in user libraries.

A derivative graph is an ordinary graph. Its new nodes are derivative
operators of the original nodes at the point, each with hand-written
kernels today: the dual-number kernels of the extrusion, the transposed
kernels of the cup products, the local Jacobians of pointwise maps, the
second-derivative methods of the contract. This plan adds the lowering of
those nodes, and derives it: the representation provides
`tangent(statements, wrt)` and `adjoint(statements, wrt)`, and the
lowering of a derivative node is the tangent, the adjoint or the tangent
of the adjoint of the statements of the operator it differentiates. So

- every lowered operator has its derivative rows without a second
  lowering written by hand;
- a derivative graph is fused and compiled like any other graph: a
  Jacobian action, its transpose or a second-order adjoint is one kernel
  group that shares the subexpressions at the point with the value;
- the derivative kernels that exist stay as the node-by-node path and are
  the reference the generated ones are tested against (N.10).

Covectors are Euclidean coefficient vectors, as in
`apply_jacobian_transpose`.

### H.2 Tangents

For `y(p) = f(x_1(p + o_1), ..., x_m(p + o_m))` the tangent statement is

```
ydot(p) = sum_t  d_t f(...) * xdot_t(p + o_t)
```

with the partial derivatives formed symbolically in the scalar DAG and
shared with the value. A Jacobian action is then one kernel that reads the
linearization point and the direction (the tangent column of the table in
A). `abs`, `min`, `max`, `select` and comparisons give the derivative of
the branch taken, which is what `Linearization::Piecewise` asks for and
`DerivativeQuality::Piecewise` reports; a compiled derivative has the
quality of the node-by-node one, and a statement whose `select` hides a
discontinuous value (a sharp TENO cutoff) is as piecewise as its kernel
is now.

### H.3 Adjoints in gather form

The adjoint of the statement above is the scatter
`xbar_t(p + o_t) += d_t f(p) * ybar(p)`. Substituting `q = p + o_t` gives
a gather with the same shape as the forward stencil:

```
xbar_t(q) = sum over terms t of  d_t f(q - o_t) * ybar(q - o_t)
```

where a term contributes only if `q - o_t` lies in the region of the
forward statement. This is the PerforAD transformation. It has no atomic
updates, vectorizes, gives results that do not depend on the number of
threads, and uses the forward ghost exchange (of `ybar`) instead of
`DMLocalToGlobal(ADD_VALUES)`. Its price is a halo wider by the stencil
radius for the fields the partial derivatives read, since they are
evaluated at shifted points; when the width does not allow it the group
is split (G.3) or the scatter form with atomics is emitted. Natural data
and exterior values are fields with their own regions, so a read across a
wall has its adjoint row like any other read, written on the extended
cells: the data parts of covectors that the library's transposes carry
now. Matrices hold the part in owned values, as now. With gather-form
adjoints the transposed kernels that `AGENTS.md` asks every operator to
write by hand come from the forward definition (N.8).

### H.4 Linearization rules

`Linearization::Approximate` (each node's own rule) and the `Frozen` rule
become `stop_gradient` inside the scalar DAG. The Picard linearization of
a WENO interior product is its statement with the nonlinear weights and
the upwind switch behind `stop_gradient`; the exact or active-branch
derivative is the same statement without it. Picard stays available and
compiled like the others: it is what forward solvers and preconditioners
use (`JacobianMode::Approximate`, the `Pmat` of the matrix-free modes;
N.10). The frozen extrusion node and `frozen_apply` of a lowered
linearization are the same statements with the frozen parts as separate
inputs.

The exact derivatives of the reconstruction weights exist as dual-number
kernels, to second order, on pencil and block stencils. The symbolic
derivatives of the lowered statements must agree with them to round-off,
including the chain rule through the domain-mean epsilon where the
library has it (the epsilon is a reduction whose tangent and adjoint are
reductions too). What the library refuses to differentiate exactly
(`TODO.md`, "Differentiable operators") the lowering refuses too, until
the statements show that the restriction was one of the hand-written
kernel and not of the scheme; each such case is reported in step 5, not
changed silently.

### H.5 Second order

Tangent and adjoint compose: the tangent of an adjoint statement is a
statement. The nodes of a second-order adjoint graph are lowered that
way, and the Hessian-vector product of a group is compiled as one kernel
group that shares the first-order subexpressions. Derivatives of the
scalar DAG exist to any order, from the first and second derivatives the
pointwise functions have. These kernels come with the first-order ones in
step 3 (N.24).

### H.6 Linearization points

A derivative kernel reads the arguments at the linearization point and
recomputes the intermediates it needs inside the group (or reads the
buffered ones, G.2). Nothing is taped per point. Values at opaque
boundaries are materialized, as the pinned intermediates are now.

### H.7 Assembly

The tangent statements of a group give its Jacobian directly: the
sparsity pattern is the set of (row value, column access) pairs, fixed
when the kernel is built, and a generated kernel fills the values on the
device for `MatSetValuesCOO`. This replaces the chain of `MatMatMult`
products with refilled slots for the nodes inside a group (N.11);
products remain only across opaque nodes. The Jacobians of adjoint
graphs, assembled by coloring today at 10 to 700 evaluations, get their
pattern and values the same way from the second-order statements.

Every assembly the library offers goes through this path, not only
Jacobians of nonlinear operators (Chris, 2026-12-17):

- **Linear operators, composed ones included**: `assemble()` and
  `assemble_into()` of a linear `ComposedOperator` (and of `as_linear()`,
  `as_multi_linear()` blocks) take the pattern and values from the
  statements, which for a linear group are their own tangent.
- **Bilinear operators with one argument frozen** (`fix_left`,
  `fix_right`, the partial Jacobians of `as_bilinear()`): the tangent in
  the free argument with the frozen one read as a field; the pattern is
  fixed, and a new frozen form refills the values (the `cache_key()` of
  the frozen form decides when).
- **Jacobians and adjoints**: `jacobian(x)` assembled, and
  `assemble_transpose()` of all of the above, from the same fill with
  rows and columns swapped (one kernel, two index maps), so an adjoint
  matrix never needs `MatTranspose`.
- **Jacobians of adjoint graphs**: from the second-order statements, as
  above.

The fill writes the linear part only; data parts stay the affine lift
they are now (`Form::boundary_lift`). Opaque nodes keep their own
assembly, joined to the generated blocks by the products that remain.
Each operator family gets this in the step that lowers it: d, the
diagonal star and pointwise maps in step 3, products, the high-order
star and TRiSK in step 4, the extrusion and the frozen extrusion node in
step 5.

## I. Backend: generated Kokkos code

### I.1 Generated Kokkos C++

The emitter writes one translation unit per compiled operator (its value,
tangent, adjoint and assembly kernels) as Kokkos functors over raw
pointers and extents, with the loop structure of G.7 for the backend the
library was built with. It is compiled with the compiler, flags and
Kokkos that built DecLib++ (recorded by CMake), linked as a shared object
and loaded.

A kernel is looked up by the hash of its printed program and the build
configuration, in this order:

1. kernels linked into the executable (**ahead of time**: a tool runs the
   application's set-up, collects the sources of every operator it
   builds, and a CMake function adds them to the application);
2. the kernel cache on disk;
3. **compilation at run time** (rank 0 compiles, the others wait and
   load);
4. the node-by-node evaluation, with one warning, when no compiler is
   available or compilation fails.

Compilation time is the cost: expected to be seconds per operator on
hosts with a precompiled Kokkos header and much longer with `nvcc` (to be
measured in step 2); hence the cache and the ahead-of-time path. The compiler itself (representation, lowering,
differentiation, passes, emitter) is C++ inside the library, so C++
applications such as GEMINA-DEC need no Python (N.2).

### I.2 Reference and fallback

The node-by-node evaluation stays, with the kernels that exist. It is the
reference the compiled path is tested against, and what runs when
compilation is off. No device interpreter of the stencil representation
is planned: the measurement in A shows it would not be worth its
maintenance. A small host evaluator of the representation is written for
the tests (K).

### I.3 MLIR, LAPIS and XLA

Not part of this plan (N.16, N.17): no exporter, no comparison and no
derivative oracle are built in its steps. They will be explored at a
later time (`TODO.md`, "Kernel fusion and code generation"). The
assessment that the original version of this plan gave, kept as a record:

- MLIR could sit in three places. As the stencil representation (the
  xDSL `stencil` dialect), its concepts match section E, but it is a
  Python framework with compile-time bounds, no boundary conditions and
  its own memory and MPI. As the loop optimizer (`affine`, `scf`), it adds
  little: fusing and tiling rectangular nests with constant offsets needs
  no polyhedral machinery, and the decisions that matter here are the
  schedule of G.2 and the wall semantics of G.3, which it does not know.
  As the code generator, direct LLVM loses Kokkos, and with it HIP, SYCL
  and the `VECKOKKOS` interoperation; LAPIS emits Kokkos source, which the
  emitter of I.1 does without an LLVM dependency.
- XLA owns its buffers and has functional semantics while the data here
  are PETSc vectors on Kokkos memory; it specializes on shapes while every
  rank has its own; its CPU backend is not built for threaded stencil
  loops; and it has no route to the HIP and SYCL devices Kokkos covers.

One property of the design keeps a later exploration cheap: the printed
program of E.6 has the shape of the `stencil` dialect (statements with
relative accesses, fields and temporaries with bounds, stores over
ranges).

## J. Interfaces

- `ComposedOperator::create(..., ComposedOptions)` with
  `evaluation = PerNode | Compiled` and schedule overrides; a process-wide
  default from a PETSc option (`-declib_kernels pernode|compiled`) and the
  cache directory from an environment variable. `PerNode` stays the
  default until the equivalence suite of K passes for the operators a
  graph uses (N.6).
- `ComposedOperator::explain()`: the groups, the schedule of each node
  (inlined, materialized, buffered), ghost exchanges with their widths,
  temporaries, hoisted coefficients and their memory, and where kernels
  came from (linked, cache, compiled, fallback).
- The operator algebra (`A * B`, sums, scaled operators) lowers through
  the same path, so `hodge_laplacian(V)` and matrix-free Krylov shells
  apply as one kernel.
- `apply_jacobian`, `apply_jacobian_transpose`, Jacobian assembly and the
  derivative operators (`tangent_operator()`, `adjoint_operator()`,
  `second_order_adjoint_operator()`) of a compiled operator, and the
  gradients and Hessian actions of a `ComposedFunctional`, use the
  kernels of H under every `Linearization` kind; the public interface
  does not change, and the solvers get compiled residuals and Jacobians
  through it.
- `StencilOperator` (step 7): an operator defined by statements written in
  C++ or Python, with the whole contract derived. A sketch of the Python
  form, to be settled in that step:

  ```python
  @dl.stencil(domain=V0, range=V0)
  def diffuse(u, geom):
      # one flux per axis, on the edges along that axis
      flux = {a: geom.star1[a] * (u.shift(a, +1) - u) for a in geom.axes}
      return geom.inverse_star0 * sum(flux[a] - flux[a].shift(a, -1) for a in geom.axes)
  ```

- Python mirrors `ComposedOptions`, `explain()` and `StencilOperator`.
  Python callback operators stay opaque.

## K. Tests

- **Equivalence with the node-by-node path**, to round-off, for every
  lowered operator and for composed graphs of them, looped as the suite
  does now: dimensions 1 to 3, both mappings, both orientations, periodic
  and bounded grids with every `AxisLayout`, natural boundary data on the
  arguments, vector-valued forms, 1, 2 and 4 ranks, stencil widths that
  do and do not force a split (G.3).
- **The contract** (`tests/test_contract.cpp`) on compiled operators:
  action, transposes, assembly and Jacobians agree with each other and
  with the node-by-node results.
- **Derivatives**: the compiled tangent, adjoint and second-order adjoint
  operators agree with the node-by-node ones to round-off, for every
  `Linearization` kind, data parts included; `check_adjoint` and
  `check_second_derivative` on compiled operators; assembled against
  matrix-free; `DerivativeQuality` unchanged by compilation.
- **Assembly**: generated assembly of linear composed operators,
  bilinear operators with one argument frozen (new frozen values
  refilled), Jacobians and every transpose against today's assembled
  matrices (same pattern after dropping explicit zeros, values to
  round-off) and against the matrix-free actions; `assemble_into` keeps
  its pattern across refills.
- **The representation by itself**: a host evaluator of statements, used
  to test each operator's lowering without the emitter, and the printed
  programs of a few graphs as golden files.
- **Discrete identities through compiled kernels**: `d d = 0`,
  conservation of n-forms under the Lie derivative, the Leibniz rule of
  the cup product.
- **Kernel provenance**: every test of compiled operators asserts that it
  did not fall back silently.
- `benchmarks/`: the baseline program becomes a benchmark of composed
  operators (node-by-node against compiled, with kernel counts), and
  `derivative_benchmark` gains compiled columns; both in the performance
  and differentiation pages of the docs.

## L. Documentation

A user-guide page on composed operators and compilation (options,
`explain()`, the cache, ahead-of-time builds, what is and is not lowered,
measured speedups), a developer page on the representation and on writing
`lower()` for a new operator (which then replaces the hand-written
transposed kernel and the hand-written derivative kernels in the contract
section of `AGENTS.md`), the stencil language page with `StencilOperator`, Doxygen and docstrings as the
conventions require, `README.md` status and `TODO.md` as steps land.

## M. Order of work

Each step is its own pull request, on Chris's go. Before them, and
independent of them, a small pull request makes the three changes of
section A that need no compiler (N.14).

1. **The representation and the first lowerings.** Fields, accesses, the
   scalar DAG, statements, regions, programs and their printed form;
   `lower()` for d, the diagonal star, pointwise and value-wise operations
   and linear combinations; the host evaluator; equivalence tests of the
   lowered programs against the operators, walls and natural data
   included. No code generation.
2. **Generated kernels.** The Kokkos emitter, compilation at run time, the
   cache, the ahead-of-time path, `ComposedOptions` and `explain()`;
   grouping, full inlining within the halo, splitting when it runs out,
   hoisting with coefficient structure, row loops (blocked in 3D). The
   benchmark of A as the acceptance test: the two operators there within a
   factor of 1.5 of the hand-written generated-style kernels. Compile
   times measured.
3. **Derivatives.** Tangent and gather-form adjoint statements; the
   lowering of the derivative nodes of derivative graphs from them (local
   Jacobians and their transposes, partial transposes, second
   derivatives), so that `tangent_operator()`, `adjoint_operator()`,
   `second_order_adjoint_operator()`, Jacobian actions and transposes and
   the gradients and Hessian actions of functionals compile behind the
   existing interface; device assembly from the pattern; `stop_gradient`
   for the `Approximate` and `Frozen` rules. Generated assembly (H.7) for
   linear operators (composed ones included), bilinear operators with one
   argument frozen, Jacobians and the transposes of all of them, for the
   operators lowered by then; steps 4 and 5 extend it to the operators
   they lower. `derivative_benchmark` gains the compiled columns, with
   assembly times.
4. **Products, walls, data and high-order stars.** The cup products with
   their masks and trace rows, fiber products, the boundary data nodes
   with their data parts, `boundary_projection`, `MaterialHodgeStar`, the
   high-order star with its closures, the linear and bilinear TRiSK
   operators, the scalar nodes as reductions; region splitting.
5. **The extrusion.** The interior product on pencils with every
   reconstruction family, limiters, face bounds, mixing ratios and
   reference states, its adjoint, the frozen extrusion node, the Lie
   derivatives, `TriskQ` and `MassFluxRatio`, the epsilon reduction; the
   derivatives from the statements checked against the dual-number
   kernels (H.4); Picard and exact linearizations both compiled. The
   switch of the global default to compiled evaluation is decided at the
   end of this step (N.6).
6. **Scheduling.** The cost model, rolling buffers, tiling across
   kernels, user overrides.
7. **The remaining operators and the stencil language for users.**
   `StencilOperator` in C++ and Python; the assembled stars, cross
   pairings and boundary stars as rows with hoisted coefficients, their
   solves through `LinearSolver` (F.1); the conversion of GEMINA-DEC's
   host-loop nodes to `StencilOperator`s or lowered graphs, in GEMINA-DEC
   pull requests, until its allowlist is empty.
8. **The audit.** Checks the end state of F.1 and closes the plan:
   - *No hand-written operator kernels.* A lint in both repositories (as
     GEMINA-DEC's host-loop lint) that fails on a Kokkos kernel, or a host
     loop over grid values, outside `src/ir/`, the generated code and an
     allowlist of non-operator kernels (setup, glue, I/O), each with its
     reason. The hand-written operator kernels that the lowerings
     replaced are deleted, with the node-by-node evaluation kept as the
     reference only where a test needs one (the dual-number kernels of
     N.10 included, until the audit retires them).
   - *One definition per operator.* An existing operator is not rewritten
     as a `StencilOperator`: its `lower()` already is its definition in
     statements. It gets the plumbing that 7a built for `StencilOperator`
     instead: `apply()`, the transposes, the derivatives and the assembly
     run its own lowered statements (the graph of the one node, compiled,
     the host evaluator only as the fallback), and its hand-written
     kernels are deleted where the lowering covers them. The simple ones
     go first (d, the diagonal star, pointwise maps), then the others by
     family. What stays around the statements: inverses, the shortcuts of
     diagonal operators, the flags for boundary data. Each family is
     measured before its kernels go: a cold first `apply()` compiles (1 to
     7 s per program), and the host evaluator is much slower than the
     kernels it would replace, so the tests need the kernel cache and
     compiled evaluation in the regular CI (below) first. A deleted kernel
     that was a test's independent reference is replaced by one in the
     tests. The audit lists the kernels that stay, with the reason. Asked
     for by Chris (2026-12-22).
   - *The user language grows.* `StencilOperator` gets natural boundary
     data and exterior values, reductions, tables and the loop node, which
     the internal statements have, so that operators written downstream
     (GEMINA-DEC's among them) can use them. What 7d needs of it comes
     with 7d.
   - *Every operator lowers.* The contract tests (`check_linear_contract`
     and the others) assert that each operator they cover lowers with no
     opaque step, in every configuration they loop over; a test lists
     every public operator class and fails on one that the contract does
     not cover.
   - *Every operator is differentiable.* The GEMINA-DEC differentiability
     audit of 2026-12-16 rerun on every model and configuration (the curl
     form included) and on DecLib++'s contract: every node `Exact` or
     `Piecewise` under the exact rule, Taylor tests of first and second
     derivatives and `check_adjoint` on the compiled operators, and no
     derivative gap of F.1 left in `TODO.md`.
   - *Every assembly is generated.* `assemble`, `assemble_into`,
     `assemble_transpose` and the Jacobians of every operator go through
     H.7.
   - *Compiled is the default.* `explain()` of every GEMINA-DEC model
     shows no node-by-node step.
   - *The regular CI runs compiled.* Every pull request's CI runs the
     test suites with compiled evaluation (`-DDECLIB_TEST_KERNELS=compiled`)
     instead of node by node, affordable with the CI kernel cache (each
     job restores the kernels of its last run and saves what its tests
     loaded): only the kernels a change touches compile. The weekly
     compiled run then stays as the cold-cache check (every kernel
     compiled from nothing), or is folded into the regular one if the
     cache makes it redundant. Asked for by Chris (2026-12-21).
   The audit writes a report (what was checked, what passed, what is
   left with the reason) and closes the plan: records the conclusions,
   moves anything left to `TODO.md`, marks this file finished at the top
   and keeps it in `plans/`.

Steps 1 to 3 give compiled values and derivatives for graphs of d, ⋆ and
pointwise operations (Hodge Laplacians, wave and diffusion operators,
their Newton and adjoint solves). Step 5 is what the transport-dominated
models need; the order of steps 4 and 5 stays as written (N.19).

GPU measurements of the generated kernels wait for a device build
(`TODO.md`, "GPU verification") and are not a step of this plan.

## N. Decisions

Chris answered every question in his review of pull request #99 on
2026-12-17. Each item gives the question in short and the decision; his
words are quoted where they add to the option that was suggested.

1. **One language or two.** Two levels: `Expr` stays the form language,
   the stencil language is added below it, used by operators and later by
   users.
2. **Where the compiler lives.** C++ in the library: lowering next to the
   operators, no Python needed by C++ applications such as GEMINA-DEC.
3. **What is generated.** Kokkos C++ source for every backend, with a
   precompiled header to keep compilation short; compile times measured
   in step 2.
4. **Run time or ahead of time.** Both, in the lookup order of I.1, with
   compilation at run time on by default; the ahead-of-time tool in
   step 2.
5. **Fallback.** The node-by-node evaluation stays as the reference and
   the fallback; no device interpreter of the new representation.
6. **When compiled evaluation becomes the default.** Opt in first
   (`ComposedOptions`, the PETSc option), default per operator kind once
   its equivalence tests pass; the switch of the global default is decided
   at the end of step 5. Decided by Chris on 2026-12-20, after the
   measurements of 5e (`results-step5e-n6.txt`): compiled evaluation is
   the global default (`-declib_kernels pernode` turns it off for a run;
   the test suites set it, so only the tests that ask for compiled
   evaluation compile).
7. **Equivalence standard.** Compiled results agree with node-by-node
   results to round-off, not bit for bit; no reassociation, fast-math or
   contraction beyond the compiler's defaults; a relative tolerance of
   1e-12 in the tests.
8. **Adjoint form.** Gather-form adjoints by default, scatter with atomics
   as the fallback; `AGENTS.md` changes to say that operators with
   `lower()` do not write transposed kernels by hand.
9. **Interface with graph differentiation.** "The graph transformations
   should be all done at this point": they are (`tangent()`, `adjoint()`
   and the derivative operators of `ComposedOperator`, section B). This
   plan adds no graph transformation; it differentiates statements to
   lower the nodes of derivative graphs (H.1).
10. **Exact derivatives of reconstructions.** "A lot of these exact
    Jacobians should already exist, but we still want to lower them into
    this language. Keep Picard linearization available for forward
    solvers/preconditioners." The exact and active-branch derivatives of
    the extrusion exist as dual-number kernels; lowering derives them from
    the statements and tests them against those kernels, and the Picard
    linearization (`Linearization::Approximate`) is lowered and compiled
    too (H.4).
11. **Assembly from statements.** The device COO fill of H.7 replaces the
    `MatMatMult` chains inside a group, in step 3.
12. **When the halo runs out.** Split the group and exchange the
    intermediate automatically, and report the width that avoids it.
13. **Hoisted coefficients.** Trade memory for arithmetic by default, with
    constant and separable structure where the geometry has it and a
    budget option.
14. **The three changes that need no compiler** (end of A). Done now, in a
    small separate pull request.
15. **Data layout.** `DMStag` vectors stay as they are (interleaved
    strata), with a layout-independent representation; blocked
    (Bricks-like) or per-stratum layouts are studied only if step 2's
    profiles show the interleaving or the number of streams limiting.
16. **MLIR.** "Let's drop MLIR and LAPIS": no exporter to the `stencil`
    dialect and no comparison in this plan (I.3).
17. **XLA.** "Let's drop XLA also, we will explore this and MLIR/LAPIS at
    a later time": no JAX oracle in this plan; the later exploration is an
    item of `TODO.md`.
18. **User-defined stencils.** `StencilOperator` in both C++ and Python in
    step 7; Python callbacks stay, opaque.
19. **Order.** Steps 4 and 5 as written: products and stars, then the
    extrusion.
20. **Imperative code.** "There shouldn't be any imperative operators left
    in GEMINA, but if there are they should be converted to graphs that
    can be lowered." Its models are graphs now; what is left are host
    loops wrapped as opaque nodes (the Gibbs–Duhem face quadrature, the
    limiters, sensors and low-order substeps of the metric brackets, the
    per-cell equation-of-state kernels). They become `StencilOperator`s
    or lowered graphs in step 7, in GEMINA-DEC pull requests that are part
    of this plan (revised 2026-12-17 with the end state of F.1: Chris
    wants every operator of GEMINA-DEC through this machinery, checked by
    the audit of step 8). No delayed execution of imperative calls.
21. **Cache and parallel compilation.** Cache in `$DECLIB_KERNEL_CACHE`
    (default `~/.cache/declib/kernels`), keyed by the printed program and
    the build configuration; rank 0 compiles.
22. **Blocking and tiling.** Blocked row loops in 3D in step 2 (tile sizes
    as options), tiling across kernels in step 6, nothing in time. "We
    will explore making the time steppers part of the graphs later": an
    item of `TODO.md`, not of this plan.
23. **Assembled operators inside graphs.** Galerkin, MGD and collocation
    stars stayed opaque in the review. Revised 2026-12-17 by the end state
    of F.1 (no hand-written operator kernels): they lower in step 7 as rows
    with hoisted per-cell coefficients, with generated action, transpose
    and assembly; their inverses stay solves (`LinearSolver`), and the
    fixed-degree Chebyshev solves of the collocation star lower as
    statement sweeps.
24. **Second order.** Hessian-vector kernels in step 3, with the
    first-order ones.
25. **Names.** `ComposedOptions`, `Evaluation::{PerNode, Compiled}`,
    `explain()`, `StencilOperator`, internal namespace `declib::ir`,
    sources in `src/ir/`.
26. **Ready-made kernels.** None are shipped (Chris, 2026-12-24): every
    kernel is compiled at its first use on a machine and then found in the
    cache, also those of the common operators whose hand-written loops go
    in step 8. Applications that must not compile at run time link theirs
    with `declib_add_kernels()`.

## O. The audit

What step 8 set out to check (section M), what was found, and what is left.

**No hand-written operator kernels.** The library's hand-written loops for
d, the diagonal and high-order stars, the cup products, the TRiSK
operators, the pencil half of transport, the fibre terms, the
density-weighted velocity and the exterior values are deleted. The
`no-host-loops` test fails on a loop over field entries outside `src/ir/`
that `cmake/host-loop-allowlist.txt` does not list with its reason;
GEMINA-DEC has had the same lint since step 7, with an empty allowlist. The
operator kernels that stay:

| Kernel | Why it stays |
|---|---|
| block, directional and sector stencils next to walls and cut cells | a statement per class of a face times every cell of its block is too large to compile |
| fluxes and traces through the walls of dual-hosted forms, inflow data and penalties of `SkewLieDerivative`, sites of the TRiSK closures | lists of boundary entries; forms on the boundary have no grid in the representation |
| Galerkin and collocation stars on their own | they multiply by assembled matrices; graphs run generated rows, or chains where these are faster |
| `VelocityGradient` | the same; on curved 3D grids with walls also in graphs (rows of hundreds of weights) |
| matrix-free Galerkin mass matrix | opt-in |

**One definition per operator.** Every other operator's `apply()`,
transposes, derivatives and matrices run its own statements, compiled, with
the host evaluator where no compiler is found (decision 26: every kernel is
compiled at its first use).

**Every operator lowers.** `check_statements()` asserts for each operator
of the contract tests, on every grid they loop over, that it and its
transpose run a generated kernel, or have statements in a graph equal to
`apply()`. The exceptions are named in the test with their reasons: solves,
forms on the boundary, boundary sites, and the two matrices above. Running a
kernel of its own is not the same as fusing with its neighbours: `TODO.md`,
section 1, lists the operators that a graph runs one by one.

**Every operator is differentiable.** On DecLib++'s side the contract runs
Taylor tests of first and second derivatives and the adjoint test on every
operator. New since the audit of 2026-12-16: exact derivatives of the WENO
presets for forms of every degree, and derivatives in inflow data with
limiters and reference states.

On GEMINA-DEC's side the quality of the tendency's linearization was read for
all 165 example configurations, as on 2026-12-16 (exact: differentiable
everywhere; piecewise: exact on the active branch of a limiter or an upwind
side; approximate: something is held fixed):

| Models | Configurations | Exact | Piecewise | Approximate | On 2026-12-16 |
|---|---|---|---|---|---|
| compressible Euler | 80 | 6 | 1 | 73 | all approximate |
| shallow water | 36 | 11 | 25 | 0 | all 17 there were approximate |
| Maxwell | 24 | 15 | 9 | 0 | the same |
| tracers | 17 | 16 | 1 | 0 | 14 of 17 approximate |
| Hodge Laplacian | 8 | 8 | 0 | 0 | the same (linear) |

The 73 Euler models hold a coefficient fixed by choice (the entropy
viscosity, the entropy-dissipation matrices, the ratios of expanding faces),
which GEMINA-DEC's `TODO.md` lists; everything around these coefficients is
differentiated. The second derivative is of the same quality as the first
in every configuration but one, `advected-density-2d`, where it is
approximate: an extrusion has no second derivative in its velocity where
the form has exterior values (`TODO.md`, section 7). The statements fuse further than before: one kernel per
tendency for Maxwell (2 to 4 before), the curl form on periodic grids (3 to
5) and the smooth Euler models (4), and 12 or 13 instead of 18 with viscous
regularization. The steps that a tendency still runs one by one: those
coefficients; the cold curve of Mie-Gruneisen (a C++ function of a scalar);
the curl form with walls (values on the boundary, the wall closure, natural
data, the circulation on open faces); and three advection models that
advect with a density-weighted velocity or with inflow data.

**Every assembly is generated**, except the matrices of the operators in
the table above and of operators given only by their action, which are
probed.

**Compiled is the default**, and the regular CI runs the suites compiled,
from the kernels of the last run; the weekly run starts with none.

**What it costs.** An operator's first use on a machine compiles its
kernel: 0.2 to 0.7 s for the common ones, 0.4 to 3 s for most of transport,
10 to 15 s for transposed WENO5 derivatives with walls in 2D and 73 s in
3D. The
tests, which build hundreds of schemes on small grids, take several times
longer the first time they run on a machine.
