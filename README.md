# DecLib++

A C++ library for discrete exterior calculus (DEC) on
[PETSc](https://petsc.org) and [Kokkos](https://kokkos.org), with a Python
interface.

DecLib++ represents differential forms as cochains on a cell complex and its
dual, and builds the operators of exterior calculus on them: the exterior
derivative, the Hodge star, the topological pairing, and operators derived from
them such as the codifferential and the Hodge Laplacian. Form data lives in
PETSc vectors, kernels are written with Kokkos for CPUs and GPUs, and every
linear operator can be handed to PETSc as a matrix-free shell or an assembled
sparse matrix, so `KSP`, `SNES` and `TS` work on it directly.

## Status

Implemented and tested on CPU (OpenMP backend):

- Topologically structured grids in 1D, 2D and 3D on `DMStag`, with periodic
  or non-periodic axes and the dual complex closed by extended boundary cells.
- Straight (inner-oriented) and twisted (outer-oriented) forms, with either
  orientation hosted on the primal grid (`GridMapping::straight_on_primal()`
  or `GridMapping::twisted_on_primal()`).
- Rectilinear Cartesian geometry (`RectilinearGeometry`), with its own uniform
  spacing along each axis and, on each bounded axis, a layout
  (`AxisLayout`): uniform primal cells (half dual cells at the walls),
  uniform dual cells (irregular boundary elements), or one of two shifted
  layouts that move dual (and primal) vertices next to the walls for
  symmetric high-order star closures: cell measures, coordinates, and the
  de Rham map that integrates a smooth form over cells.
- Mapped (curvilinear) geometries: the image of a rectilinear reference grid
  under a smooth map given in C++ or Python (`AnalyticGeometry`), under
  continuous piecewise-polynomial coordinates of degree 1–5
  (`PolynomialGeometry`), or through vertex coordinates (`VertexGeometry`),
  with measures, coordinates, de Rham maps and the interpolant integrated on
  the curved cells (tangents and normals follow each cell), dual vertices at
  reference-centre images or barycentres, shift-periodic seams, proxy
  reconstruction with Piola maps, checkpoints with XDMF curvilinear output
  (an analytic mesh reloads without its map as its degree-2 interpolant),
  curved plots in `declib.post`, and the diagonal star on orthogonal maps
  (stretched spacing, polar grids) with materials averaged over the curved
  diamonds and tensors along the grid lines; separable maps
  (`AnalyticGeometry::separable`) with exact measures and rectilinear XDMF
  meshes; second-order Poisson solves with materials on the annulus.
- Operators: exterior derivative, diagonal Hodge star, duality pairing and
  pairing adjoints, codifferential, Hodge Laplacian, mass.
- High-order Hodge stars (orders 4 and 6) on rectilinear grids:
  tensor-product cell-average/point stencils (`HodgeOptions`, PAM and Full
  variants), one sparse stencil per primal-dual pair and its exact Krylov
  inverse, so star star = ±1 and the codifferential stays the adjoint of d;
  symmetric truncation at walls on the uniform layouts and symmetric
  closure blocks on the shifted ones (second order at the walls, third-order
  Poisson). The summation-by-parts variant (`HighOrderVariant::Sbp`) on the
  uniform layouts: norm factors per axis, a sparse SPD boundary star,
  norm-weighted dual data (`star_reduction`, `set_boundary_values` with
  options), and 0-form Poisson of order 3 and 4 with Dirichlet and Neumann
  data, also on orthogonal maps (Lamé coefficients in the norms; the
  annulus keeps orders 3 and 4).
- Galerkin Hodge star (`HodgeScheme::Galerkin`) on rectilinear and mapped
  geometries, orthogonal or not: the mass matrix of tensor-product Whitney
  forms (order 2) or mimetic Galerkin difference forms (orders 4 and 6,
  `HodgeOptions::mgd()`, high order up to the walls) on primal or dual
  cells, one sparse matrix per primal-dual pair and its exact Krylov
  inverse, scalar, diagonal and full tensor materials inside the integrals;
  Poisson solves of order 2, 4 and 6 on curvilinear grids. The cross-paired
  MGD variant (`GalerkinVariant::CrossPaired`) keeps cell integrals on both
  complexes: one basis per grid joined by the metric-free cross pairing
  (`HodgeStar::cross_pairing()`, `CrossPairing`), a solve in each
  direction, symmetric in the cross pairing, sparse blocks for mixed
  systems (`examples/mgd_cross_paired_poisson`). The cell integrals run in a Kokkos kernel; `HodgeOptions::matrix_free`
  applies the mass matrix without storing it. The boundary star and the
  proxy reconstruction (`ProxyReconstruction`, `order` 4 or 6) use the
  same MGD basis.
- Collocation Hodge star (`HodgeScheme::Collocation`,
  `HodgeOptions::collocation()`) of order 4 and 6 on rectilinear and mapped
  geometries, orthogonal or not: the high-order form of
  the metric-averaged star, a point stencil of the metric between
  deconvolutions. Its mass matrix is the summation-by-parts star on
  rectilinear grids and orthogonal maps (`CollocationVariant::Mass`), and a
  metric-free pairing of deconvolutions, inverted by a fixed polynomial,
  turns it into a star between cell integrals on both complexes that is
  symmetric in that pairing (`CollocationVariant::CrossPaired`); three
  metric stencils (`MetricStencil::Averaged` with a positivity check,
  `Collocated` and `Split`, positive definite on every valid map); scalar,
  diagonal and full tensor materials; orders 4 and 6 for the stars, the Hodge Laplacian and Maxwell
  eigenvalues on skewed periodic maps. Walls on both uniform layouts: the
  summation-by-parts closures (wall rows of order 2 and 3, Neumann problems
  3/4 for 0-forms and 2/3 for 1-forms), with the forward star writing the
  natural data of its result, edges and corners of the box included. A
  boundary star (face mass matrices with the surface metric) and a
  comparison with the MGD stars on the theory page. Per pair the metric
  can sit on the dual side instead (`HodgeOptions::sparse_from` set to
  `Complex::Dual`, every metric stencil and material), which makes
  the star from dual forms explicit (twisted 2 to straight 1 for 3D
  Maxwell, say): orders 4 and 6 periodic, wall rows 2 and 3; Maxwell with
  both applied stars explicit conserves energy to round-off on periodic
  maps (`examples/collocation_maxwell`, 3.5 to 4 times faster per step
  than a CG solve with the 1-form mass matrix); mixing the two sides with
  walls is not energy-conserving at orders 4 and 6.
- Discrete geometric Hodge star (`HodgeScheme::DiscreteGeometric`) on
  rectilinear and mapped geometries: Codecasa–Specogna–Trevisan
  piecewise-uniform cell matrices (with a 2D version), symmetric positive
  definite and exact for uniform fields (patch test) on any quadrilateral
  and for hexahedra with planar faces, with materials; second-order Poisson
  solves on curvilinear grids.
- Metric-averaged Hodge star (`HodgeScheme::MetricAveraged`) on rectilinear
  and mapped geometries: the Toy–Nair C-grid metric conversion generalized
  to every degree in 1D–3D, a point stencil with four-point averaged cross
  terms, symmetric, the diagonal star on orthogonal grids and exact for
  uniform fields on affine maps, with a positive-definiteness check at
  creation and materials; second-order Poisson solves on curvilinear grids.
  Per pair the sparse side can be the dual one (`sparse_from`), which
  keeps Maxwell with one pair on each side energy-exact with walls.
- Full symmetric positive definite tensor materials (anisotropic
  coefficients off the grid axes) in the Galerkin, discrete geometric and
  metric-averaged stars, with the matrix inverse as reciprocal and
  checkpointing; exact under affine changes of variables.
- Mixed formulations on curvilinear grids: `[⋆, d†⋆; ⋆d, 0]` keeps every
  block sparse when one direction of the star is a dense inverse, with
  PETSc's `selfp` Schur preconditioner as the lumped star
  (`examples/curvilinear_mixed_poisson`).
- Material Hodge stars: diagonal stars weighted by a positive, spatially
  varying scalar or diagonal-tensor coefficient (`Material`), averaged over
  each primal–dual diamond (point, arithmetic, harmonic or layered), with
  coefficients from functions, per-cell values, 0-forms or checkpoint files,
  and the weighted codifferential, Hodge Laplacian and mass (`MaterialSet`).
- Operator algebra: composition, sums, scaling, transpose, identity,
  diagonal operators, exact diagonal inverses and Krylov (`KSP`) inverses (through
  `LinearSolver`), with type checks when
  operators are built.
- One capability contract for every operator, checked by a single test:
  action, matrix-free adjoint action (coefficient transpose and pairing
  adjoint), assembly, assembled transpose, in-place reassembly, and for
  nonlinear operators the Jacobian, Jacobian-vector and vector-Jacobian
  products, with exact or approximate Jacobians.
- Essential (Dirichlet-type) boundary conditions as constrained degrees of
  freedom, with the relative Hodge Laplacian dPδ + δd for k-forms, and
  natural boundary data on the extended dual boundary cells. All four traces
  of the Hodge Laplacian problem (tr u, tr δu, tr ⋆u, tr ⋆du, weighted with
  materials) can be declared on the space, and the Hodge Laplacian of an
  expression reads them as the constant part of an affine operator.
- Bilinear operators with frozen-argument linearizations, nonlinear operators
  with exact or approximate Jacobians, and functionals with gradients in the
  dual space.
- The cubical cup product as a wedge of straight forms (topological, exact
  Leibniz rule; plain or symmetrized), with scalar, dot and cross fiber
  products for bundle-valued forms, and the product of straight and twisted
  forms as its pairing adjoint (`AdjointCup`: exact Frobenius identity,
  Leibniz rule and graded commutativity, the TRiSK kinetic energy product),
  and the product of two twisted forms from Whitney triple forms
  (`WhitneyCup`: exact Leibniz, Frobenius and graded commutativity; the
  TRiSK R and C-grid average as `1 ∧ x`); dual-hosted results carry trace
  values on the extended boundary cells.
- TRiSK operators on 2D structured grids (either grid mapping, walls,
  rectilinear and mapped geometries): `TriskR` (combinatorial or metric
  weights, mass preserving), `TriskW` derived from R (exact PV compatibility
  and antisymmetry, half and quarter cells at walls), the kinetic energy
  product `TriskPhi`, `KineticEnergy` and the energy-consistent `MassFlux`
  for every Hodge star (also Gassmann's blended energy, the Hollingsworth
  energy with its cross weight matched to `TriskQ`, which is neutrally
  stable about uniform flows, and user sums of mapped energies), the
  potential vorticity helper, and the PV flux
  `TriskQ` (energy-conserving or accurate coefficients; centred, APVM or
  WENO edge values; Kelvin wall rules that keep total circulation), the
  energy-conserving upwinded mass flux `MassFluxRatio` (upwind or WENO
  depth), the wall closure `TriskWallClosure` of `twisted_on_primal` (wall
  Bernoulli values and wall circulation: energy, total circulation and PV
  compatibility exact), open boundaries with either mapping (open faces in
  `TriskW`, `TriskQ` and the closure with `twisted_on_primal`: Bernoulli
  port data and the PV flux of the open edges; boundary flux slots and
  `TriskOpenBoundary` with `straight_on_primal`; energy-stable
  Flather-type radiation conditions; mass, energy and circulation change
  only by boundary fluxes, PV compatibility exact), the closures as graph
  nodes (exact or piecewise derivatives with data parts), and a shallow
  water example.
- The extrusion interior product of Mullen et al. (2011) with centered
  (order 2, 4 or 6, bilinear), upwind, WENO3 and WENO5 reconstructions, a WENO family configured by
  `ReconstructionOptions` (order 3, 5 or 7; Z (default), Jiang–Shu and Z+ weights,
  domain-mean or fixed epsilon, by default the one each rule keeps its order
  with; precomputed tables on irregular wall cells),
  WENO-CU6, TENO5, TENO6 and TENO8 with sharp, smooth or adaptive cutoffs, the
  adaptive-order WENO-AO(5,3) and CWENO-Z,
  limiters (TVD limited linear with MC, Koren and superbee
  slopes, MP5, extremum-preserving PPM, and the monotonicity-preserving clip
  after any WENO, TENO or adaptive-order rule), THINC-BVD (the face values
  of the THINC function where they give the smaller boundary variation)
  after any of those rules up to order 6, recommendations by use from a
  comparison study (`tools/studies/extrusion-reconstructions/`), its
  exact pairing adjoint, and the
  Lie derivative by Cartan's formula with every reconstruction
  (`LieDerivative`, nonlinear for WENO, with the exact Jacobian for the
  differentiable rules on pencils and block stencils (fixed epsilon,
  smooth TENO cutoff; forward-mode differentiation of the reconstruction,
  `InteriorProduct::derivative_in_form`; on n-forms also the domain-mean
  epsilon of the WENO3 and WENO5 presets, through its chain rule) and the
  Picard linearization otherwise;
  `lie_derivative` as a linear operator for centered and upwind). The vector field is a flux (a twisted
  (n−1)-form) or a straight vector-valued 0-form, interpolated at order 2, 4
  or 6 (order 6 with a sixth-order product on pencils without face bounds), so WENO3 and WENO5
  reach third and fifth order and TENO6 and WENO-CU6 sixth. The reconstructions
  read rows of cells along each swept axis (pencils) or multi-dimensional
  blocks (`ExtrusionStencil::Block`: least-squares polynomials on 3^n and
  5^n cells with the multi-resolution WENO of Zhu and Shu, or with the
  directional candidates of Dumbser and Käser, or with sector (corner-block)
  candidates; Jiang–Shu, Z and TENO weights on all three; limited linear
  blocks with the Barth–Jespersen limiter; face bounds,
  mixing ratios and smooth upwind switches work on them). Bundle-valued
  forms are advected componentwise (trivial bundles) or with the
  velocity-gradient term of the tangent and cotangent bundles
  (`VelocityGradient`). On mapped geometries the extrusion runs on the
  reference grid (reference velocity `J⁻¹X`, or flux over `det J`), for
  every reconstruction, limiter and the Lie derivative of scalar, trivial-
  and tangent/cotangent-bundle forms (`VelocityGradient` by the chain rule
  with `J⁻¹`), with the rates of the rectilinear grids on smooth maps and
  on vertex (degree-1) grids, where the velocity conversions read a smooth
  grid Jacobian (sixth-order differences of the map) and the nonlinear
  weights read the physical densities (`IndicatorSpace`, also selectable
  on any map); the
  fourth-order face density of `DensityWeightedVelocity` corrects its cell
  densities for the variation of `det J` and stays fourth order.
- Bound-preserving limiters of the upwind-biased reconstructions of
  densities: positive face values (`FaceBound::Positive`) and mixing-ratio
  transport of a density by a carrier with local, global or relaxed bounds of
  the ratio (`MixingRatio`, `RatioBounds`), so that forward Euler and SSP
  Runge–Kutta steps keep positivity and ratio bounds (such as the
  invariant domain of compressible Euler in mass and entropy density) under
  a CFL condition; time-step free, frozen with the WENO weights, exact
  adjoints.
- Reference states for the extrusion reconstructions (`ReferenceState`,
  `LieOptions::reference`): every rule reconstructs the deviation from a
  stored equilibrium and the reference adds its centered face values, so the
  states `alpha_ref + c mu` get single-valued centered face values from
  either upwind side and a smooth perturbation of a rough background keeps
  the rule's order; affine linearizations with their lift. Lakes at rest set
  from centre values are steady to round-off with or without one
  (`docs/theory/well-balanced-reconstruction.md`). Ratio references
  (`ReferenceState::carrier` with a `MixingRatio`) transport a carried
  density with the reference's face ratio times the carrier's flux, and
  supplied face values (`ReferenceFace::Supplied`) give the secant ratio a
  stratified rest state asks for: thermal shallow water lakes and
  hydrostatic columns of any stratification are balanced to round-off
  (`examples/hydrostatic_balance`). Centered reference faces of order 4 and
  6 (`ReferenceState::face_order`) carry the reference in motion at the
  rule's order (order 2 caps a moving perturbation at second order).
  Limiters with a reference bound the total and blend toward a balanced
  low-order value: `FaceBound::Positive` with the reference `-b` is the
  hydrostatic reconstruction (nonnegative depths at a dry shore, a lake at
  rest kept), and finite bounds of a ratio reference keep the ratio in its
  bounds with the clip starting from the reference's face ratio, on pencil
  and block stencils alike. On mapped
  grids the geometric carrier (`ExtrusionOptions::geometric_carrier`)
  reconstructs physical densities and moves them with the physical flux, so
  a uniform density under a divergence-free flux is steady to round-off for
  every rule (also on jittered degree-1 grids), and secant face ratios
  balance a stratified atmosphere at rest over a mountain on a
  terrain-following grid. An offset reference on scalar `n`-forms runs in
  one kernel pass (`ReferenceState::single_pass`: the cost of the plain
  rule), and the differentiable rules keep their exact Jacobians with
  offset references and unbounded ratio references. The user guide's
  "Choosing a reference" gives the measured recommendations by situation.
- Pointwise algebra and special functions on 0-forms (values) and n-forms
  (densities): `+ - * /`, powers, `exp`, `log`, `sqrt`, trigonometric and
  hyperbolic functions, `abs`, `atan2`, `min`, `max` and user Kokkos
  functors (`PointwiseMap`, `PointwiseBinaryMap`, `declib::pointwise`), with
  exact diagonal Jacobians.
- Value-wise operations on forms of any degree (`declib::valuewise`,
  `PointwiseMap::on_values`): the same functions of the coefficients, for
  schemes that weight cochains one value at a time, fused and
  differentiated in graphs like pointwise ones; `layout_identity` between
  spaces of one layout and the transposes of bilinear operators in one
  argument (`transpose_left`, `transpose_right`) as graph nodes.
- Composed operators (`Expr`, `ComposedOperator`): any expression of
  linear, bilinear and nonlinear operators, linear combinations and
  pointwise operations, with its structure found from the graph (linear,
  affine, bilinear, nonlinear), views as linear, bilinear and nonlinear
  operators, and exact or approximate Jacobians (per-node rules, frozen
  nodes) by forward sweeps, reverse sweeps (adjoints) and assembled from
  the algebra. `LieDerivative` is one. Operators may have several
  outputs, with block Jacobians.
- A stencil representation of composed operators (internal, `src/ir/`):
  graphs lower to programs of statements over the strata of the grid (d,
  the diagonal Hodge star, pointwise and value-wise maps, linear
  combinations and fused chains, the cup products and fiber products with
  the natural data they write at walls, the high-order stars applied
  forward and the material star with its coefficient as an input, whose
  per-axis factors are one-dimensional tables, the TRiSK operators R, W,
  Phi, the kinetic energy and the mass flux as the rows of their
  host-assembled matrices, the sparse Galerkin (Whitney and MGD),
  discrete geometric and metric-averaged stars as the rows of their
  matrices with the metric as coefficient fields (the MGD wall columns
  reading natural data), the collocation stars and the cross pairings as
  chains of small kernels, the PV flux `TriskQ` and the depth ratio
  `MassFluxRatio` with their centered, APVM, upwind and WENO edge values
  computed in the kernel, the density-weighted velocity on periodic
  grids, and forms scaled by pairs, inner products, integrals, sums,
  maxima, minima and the numbers of a GlobalSpace as reductions, and the
  extrusion interior product with the pencil reconstructions and limiters
  on periodic rectilinear grids and at walls (forms on the primal cells,
  the faces' wall classes as branches on tables, exterior values read where
  a form has them), its branches as selects and the domain-mean WENO
  epsilon as a reduction; other nodes stay opaque calls),
  with a
  printed form and a host evaluator that the tests check against the
  node-by-node evaluation. By default (`ComposedOptions{Evaluation::Compiled}`;
  `-declib_kernels pernode` turns it off) a composed operator runs generated
  Kokkos kernels for its lowered nodes, compiled at run time and cached on
  disk, falling back to node-by-node evaluation with a message when they
  cannot be built; `explain()` shows the program and where its kernels
  came from. Consecutive lowered nodes run as one kernel, recomputing the
  intermediate values they read instead of storing them, as far as the
  ghost layers allow and where a cost model finds it cheaper than storing
  them, or, on host backends, computing values such as face fluxes once
  per point into rolling buffers of the loops that read them
  (`ComposedOptions::schedule` overrides it per node); on 128³ cells `⋆d⋆d u + u³` runs within 1.2 times a
  hand-written fused kernel on one thread, and the nonlinear diffusion
  `⋆⁻¹d⋆((u u + 1) ⌣ d u)` within 1.4 times. Kernels can be collected and
  linked into an application ahead of time (`DECLIB_KERNEL_COLLECT`,
  `declib_add_kernels()` in CMake), so it needs no compiler at run time.
  The tangent, adjoint and second-order adjoint operators of a compiled
  operator are compiled too: transposes lower to their rows in gather form
  (no atomics), with their data parts on the cells outside the domain at
  walls, and local derivatives to the derivatives of the node's
  statements, and the Jacobian products of a compiled operator run them.
  Its matrices (`as_linear()`, `fix_left()`/`fix_right()`, Jacobians,
  their blocks and transposes, the Jacobians of its derivative graphs) are
  assembled by a generated kernel that writes the values of a fixed COO
  pattern, and refilled in place (about 12x faster than the products of
  the node matrices on a 2D Laplacian plus pointwise terms).
- Stencil operators (`StencilOperator`, Python `dl.stencil_operator`):
  operators written as statements on the grid (values of the inputs and of
  coefficient forms at nearby elements, arithmetic, built-in functions,
  selects), with the action (generated kernel or host evaluator), the
  derivatives in each input with matrix-free transposes and generated
  assembly, the second derivatives, linearity and derivative quality all
  derived from the statements; they are nodes of composed operators and
  fuse with the nodes around them. Statements can call a C++ function at
  every point (`PointFunction`: an iteration, a quadrature).
- Composed functionals (`ScalarExpr`, `ComposedFunctional`): scalar nodes
  (`pair`, `inner`, `integral`, `sum_of`, `max_of`, `min_of`, scalar
  arithmetic and functions) over composed operators, with gradients by
  reverse mode (one evaluation and one reverse sweep), as dual forms or
  coefficient covectors; with `ComposedOptions{Evaluation::Compiled}` the
  gradient and Hessian actions run generated kernels.
- Derivative graphs (`tangent`, `adjoint`): derivatives of expressions as
  expressions, differentiable again (second derivatives of every
  pointwise function, nonlinear operator, interior product and
  `NaryOperator` that declares them, also when defined in Python); operators of any number of inputs
  (`NaryOperator`);
  scalars scaling forms; gradients of composed functionals as expressions
  (`gradient_expression`), whose Jacobian is the Hessian.
- Differentiability: every operator declares the quality of its
  derivatives of each order (`DerivativeQuality`: exact, piecewise for the
  active branch, approximate, none) and graphs report the weakest node
  (`derivative_quality`); the `Piecewise` linearization kind takes the
  active-branch derivative of piecewise-smooth schemes (sharp TENO,
  limiters, MP5, PPM, THINC-BVD, face bounds with the clip of the product
  correction in the velocity too, mixing ratios with the carrier as a graph
  input too, both on pencil and block stencils, the upwind side,
  abs/min/max);
  `ComposedOperator` builds and keeps its tangent, adjoint and second-order
  adjoint (vector-Hessian-vector) operators and applies second
  derivatives; functionals give Hessian actions (`hessian_action`) and
  inner products Riesz representatives (`riesz`); frozen transports are
  differentiable in their frozen point (`InteriorProduct::frozen_extrusion`,
  to which `frozen_apply` of interior-product linearizations lowers, with
  the derivative in the upwind side under smooth switches), and so are the
  frozen Lie-derivative transports of Lie–Poisson brackets (`frozen_apply`
  of `vector_field_jacobian()` with either fiber term, of `d P K` and of
  sums, transposes and pairing adjoints of them); the density-weighted
  velocity `F / rho_bar` is a graph node with exact second derivatives; the derivative
  of the interior product in the velocity is matrix-free and exact under
  smooth upwind switches; interior products and Lie derivatives with
  nonlinear reconstructions have second derivatives (the second derivative
  of the weights by nested forward-mode differentiation, on pencil, block,
  directional and sector stencils); the TRiSK PV flux and depth ratio are graph
  nodes of the velocity, mass and flux they read (`TriskQ::node`,
  `MassFluxRatio::node`, exact in the potential vorticity and the mass with
  the WENO weights differentiated); the material coefficient of the diagonal Hodge
  star is a graph input with exact first and second derivatives
  (`MaterialHodgeStar`, `material_mass`); scalar parameters are forms of a
  `GlobalSpace` (numbers on rank 0, in multi-forms with fields) whose
  numbers enter graphs through `component()`; `check_adjoint` and
  `check_second_derivative` verify them, and the contract tests run them
  for every operator; `benchmarks/derivative_benchmark` measures their
  cost (tangents and adjoints a few evaluations, partial transposes
  matrix-free at the cost of the forward products), and the Jacobians of
  adjoint graphs assemble by coloring; gradients of solved problems are the
  adjoints of their converged residuals (`LinearSolver::solve_transpose`
  on the residual graph's Jacobian), tested end to end against finite
  differences for steady problems with coefficient and boundary-data
  controls and for explicit and implicit time loops, and used by a worked
  inverse problem that recovers a diffusion coefficient with L-BFGS
  (`examples/inverse_coefficient`).
- Boundary data in graphs: nodes that put exterior values, natural data
  and essential values on a form (`with_exterior_values`,
  `with_boundary_values`, `with_natural_values`, `with_essential_values`)
  and read them back (`boundary_values`),
  strong inflow (`impose_inflow`), and boundary pairings as scalar nodes
  (`boundary_pair`, `boundary_inner`), so data that change in time are
  parameters of the graph.
- Mixed systems: products of form spaces (`MultiFormSpace`) whose elements
  (`MultiForm`) keep all components in one monolithic vector with
  zero-copy component views, block operators (`MultiOperator`, a kind of
  `LinearOperator`: either acts on forms or multi-forms and they mix in
  the operator algebra) with the full operator contract, assembled as `MATNEST` or as one monolithic
  matrix, essential conditions on mixed systems, and block Jacobians of
  bilinear operators (`BilinearOperator::jacobian`).
- Linear problems and solvers (`LinearProblem`, `LinearSolver`,
  `NullSpace`) on PETSc `KSP`: essential conditions eliminated and natural
  boundary data moved to the right-hand side automatically, null spaces and
  transpose null spaces, block systems as `MATNEST` with `PCFIELDSPLIT`
  splits named after the components and a user Schur complement
  preconditioner, matrices refilled only when the operator changes, and no
  `KSP` for identity and diagonal problems (explicit time stepping).
- Nonlinear problems and solvers (`NonlinearProblem`, `NonlinearSolver`) on
  PETSc `SNES` (or a safeguarded Anderson iteration whose step check can
  reject a mixed iterate): residuals σ S x + τ F(x) − b with coefficients, shift
  operator and right-hand side that change between solves (implicit time
  steps), exact, matrix-free exact, Jacobian-free Newton–Krylov,
  active-branch (Newton on piecewise-smooth residuals) or approximate
  (Picard) Jacobians chosen automatically or by mode, essential conditions
  held fixed, natural boundary data read by every residual, and block
  systems with field splits. `NonlinearOperator` takes forms or
  multi-forms, and `NonlinearOperator::from_functions` gives residuals that
  are not expressions of the library's operators (a function with optional
  exact and approximate linearizations) to the same nonlinear and linear
  problems.
- Eigenvalue problems (`EigenProblem`, `EigenSolver`) on SLEPc `EPS`
  (optional): the eigenpairs nearest a target by shift-and-invert, Hermitian
  pencils and non-Hermitian problems with complex eigenvalues, essential
  conditions by restriction to the free values, every copy of repeated
  eigenvalues (checked by a deflated second solve), and mixed pencils whose
  mass vanishes on some components (the mixed Hodge Laplacian) solved
  without their infinite eigenvalues.
- Inflow data on non-periodic grids: exterior values of a form
  (`set_exterior_values`, the de Rham map outside the domain), read by the
  interior product on the upwind side of faces and by `LieDerivative` in
  both Cartan terms; outflow faces reconstruct from inside. Forms hosted
  on the dual complex are closed by boundary fluxes on their cut cells.
- The de Rham map of vector fields (`from_vector_field`): tangential line
  integrals for 1-forms and normal fluxes for (n−1)-forms, with the normal
  set by the edge or face orientation. In 2D a degree-1 form names which
  one it is.
- Topological pairings, Hodge stars and inner products of the domain and of
  its boundary (`TopologicalPairing`, `InnerProduct`, `BoundaryHodgeStar`,
  `BoundaryTopologicalPairing`, `BoundaryInnerProduct`). Boundary form
  spaces (`FormSpace::boundary_space`) hold traces of primal-hosted forms
  (`Trace`) and natural boundary data of dual-hosted ones, one value per
  boundary cell; the boundary star is a diagonal, assemblable operator
  between them with codimension-1 measures (on curved or non-orthogonal
  boundaries the Galerkin, discrete geometric or metric-averaged boundary
  star, second order on curved faces), and the boundary pairing makes
  summation by parts exact with its boundary term. The boundary exterior
  derivative (`BoundaryExteriorDerivative`) acts on boundary spaces of both
  complexes (d∘d = 0, tr d = d tr, Stokes on the boundary cells), with the
  mean over the ends of a boundary edge as a coefficient (`BoundaryMean`), and
  essential conditions can be given as boundary forms.
- Connections and the covariant exterior derivative d∇ for tangent-,
  cotangent- and R^r-valued forms. Forms use the global Cartesian frame, so
  the connection is trivial on every geometry and d∇ is d on each fiber
  component; the codifferential and Hodge Laplacian of bundle-valued forms
  use d∇.
- Checkpointing to HDF5 through PETSc's HDF5 viewer (`CheckpointFile`,
  when PETSc has HDF5): meshes and forms, single values or time series,
  restarts in append mode, files independent of the number of MPI ranks.
  Point values and vector proxies of k-forms at cell centres or vertices
  (`ProxyReconstruction`), and XDMF files for ParaView and VisIt.
- Post-processing in Python without PETSc (`declib.post`, h5py and NumPy):
  checkpoint files into NumPy arrays (repeated periodic plane dropped, time
  series read step by step), densities, vector proxies identical to
  `ProxyReconstruction`, norms, differences and exact restriction to
  coarser meshes. Mesh plots of the primal and dual complexes (matplotlib in
  1D/2D, pyvista in 3D) with interior and boundary cells, quadrature points,
  tangents, normals and index labels. Field plots of 0- and 1-forms in 1D,
  scalars and vectors (quiver or magnitude) in 2D with matplotlib, and in
  3D with pyvista (slices, volume, isosurfaces, glyphs), and animations of
  time series as GIF or MP4.
- Python bindings (pybind11) with petsc4py interop, tested serially (on
  four pytest-xdist workers) and on four MPI ranks.
- A CMake package: `find_package(DecLib)` from an install prefix or a build
  tree gives the target `DecLib::declib` with its dependencies.

The Hodge Laplacian converges at second order for every form degree in 1D–3D
on both grid mappings, periodic or with essential conditions, and the test suite checks the discrete identities
(d∘d = 0, Stokes, ⋆⋆ = ±1, adjointness, Leibniz) on 1, 2 and 4 MPI ranks.
Energy-conserving advection built from the interior product and its adjoint
conserves the discrete energy to round-off (relative drift about 1e-14).

Not yet implemented: GPU verification, connections with non-identity
transport, and unstructured grids on `DMPlex`.
[`TODO.md`](TODO.md) lists the remaining work.

## Example

The Laplacian ∇²u = ⋆⁻¹ d ⋆ d u of a 0-form on the periodic unit square:

```cpp
#include <declib/declib.hpp>

using namespace declib;
auto topo = stag::Topology<2>::create(PETSC_COMM_WORLD, {.cells = {64, 64}});
auto geom = stag::RectilinearGeometry<2>::create(topo, {.lengths = {1.0, 1.0}});
auto M    = DiscreteManifold::create(topo, geom);

auto V0  = M->space(0, Orientation::Straight);   // values on primal vertices
auto V1  = M->space(1, Orientation::Straight);   // primal edges
auto tV1 = M->space(1, Orientation::Twisted);    // dual edges

OpPtr lap = inverse(HodgeStar::create(V0)) * ExteriorDerivative::create(tV1)
          * HodgeStar::create(V1) * ExteriorDerivative::create(V0);

Form u = V0->from_function([](auto x, auto v) { v[0] = std::sin(2 * M_PI * x[0]); });
Form f = (*lap)(u);          // apply matrix-free
Mat  A = lap->assemble();    // or as a PETSc matrix
```

```python
import declib as dl

topo = dl.StagTopology((64, 64))
M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
S, T = dl.Orientation.STRAIGHT, dl.Orientation.TWISTED
V0, V1, tV1 = M.space(0, S), M.space(1, S), M.space(1, T)

lap = (dl.inverse(dl.HodgeStar(V0)) @ dl.ExteriorDerivative(tV1)
       @ dl.HodgeStar(V1) @ dl.ExteriorDerivative(V0))
A = lap.assemble()           # petsc4py.PETSc.Mat
```

Complete programs are in [`examples/`](examples/) and run as part of the tests.

## Concepts

- **`DiscreteManifold`** joins a `Topology` (the cell complex and its dual), a
  `GridMapping` (which complex hosts straight forms and which twisted ones)
  and a `Geometry` (measures and coordinates). Metric-free operators such as d
  and the pairing never read the geometry.
- **`FormSpace`** is the space of forms of one `FormType` (degree,
  orientation, bundle). Spaces are cached by the manifold; each has its own
  PETSc `DM` layout.
- **`Form`** holds the values: a `VECKOKKOS` vector plus a ghosted local copy
  for kernels.
- **`LinearOperator`** maps one space to another. It can apply itself, its
  transpose and its adjoint under the duality pairing, and present itself to
  PETSc as a `MATSHELL` or an assembled matrix.

The design and the reasons behind it are in
[`docs/design/declibpp-design.html`](docs/design/declibpp-design.html) and
[`docs/developer/architecture.rst`](docs/developer/architecture.rst).

## Repository layout

| Path | Contents |
|---|---|
| `include/declib/` | Public headers: `core`, `topology`, `mapping`, `geometry`, `manifold`, `forms`, `operators`, and the structured backend `stag` |
| `src/` | Implementation; `src/stag/stencil.*` holds the Kokkos stencil engine |
| `python/declib/` | Python package (pure Python, wrapping the extension) |
| `python/src/core.cpp` | pybind11 extension `declib._core` |
| `tests/`, `python/tests/` | GoogleTest and pytest suites |
| `examples/` | Quickstart programs in C++ and Python |
| `benchmarks/` | Timing programs (`hodge_star_benchmark`, `derivative_benchmark`) |
| `cmake/` | Template of the CMake package configuration (`DecLibConfig.cmake`) |
| `docs/` | Sphinx documentation, the design document, Doxygen config |
| `.github/workflows/` | CI (build and test) and docs (build and deploy) |
| `TODO.md` | Remaining work, with what marks each item done |

## Building

Requirements: a C++20 compiler, CMake 3.24+, MPI, and PETSc 3.22 or later
(tested with 3.22 and 3.26) configured with Kokkos and real scalars. For
Python: Python 3.10+, petsc4py and pybind11.

Build PETSc with Kokkos (HDF5, SLEPc and petsc4py are optional):

```bash
./configure --prefix=$HOME/petsc --with-cc=mpicc --with-cxx=mpicxx --with-fc=0 \
    --with-debugging=0 --with-openmp=1 \
    --with-kokkos=1 --download-kokkos=1 --download-kokkos-kernels=1 \
    --download-hdf5=1 --download-slepc=1 --with-petsc4py=1
make && make install
```

Then build and test DecLib++:

```bash
export PKG_CONFIG_PATH=$HOME/petsc/lib/pkgconfig
export Kokkos_DIR=$HOME/petsc/lib/cmake/Kokkos
cmake -S . -B build -DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_C_COMPILER=mpicc \
      -DDECLIB_BUILD_PYTHON=ON -DPython_EXECUTABLE=$(which python)
cmake --build build -j
PYTHONPATH=$HOME/petsc/lib ctest --test-dir build -j 4 --output-on-failure
```

To use DecLib++ from another CMake project, install it and call
`find_package(DecLib)`; PETSc, Kokkos and MPI are found where DecLib++ found
them:

```bash
cmake --install build --prefix $HOME/declib
```

```cmake
find_package(DecLib 0.1 REQUIRED)          # -DCMAKE_PREFIX_PATH=$HOME/declib
target_link_libraries(my_app PRIVATE DecLib::declib)
```

The Python package then works in place with
`PYTHONPATH=$PWD/python:$HOME/petsc/lib`. To read and plot checkpoint files
on a machine without DecLib++ or PETSc, `pip install "./python[plot]"`
installs the package without the compiled extension, which is enough for
`declib.post`. See
[`docs/getting-started/installation.rst`](docs/getting-started/installation.rst)
for all CMake options and version notes (for example, petsc4py 3.22 needs
Cython older than 3.1).

## Documentation

The documentation combines Doxygen, Breathe and Exhale for the C++ API with
Sphinx autodoc for the Python API. CI builds it with warnings treated as errors
and deploys it to GitHub Pages from `main`.

```bash
sudo apt-get install doxygen graphviz
pip install -r docs/requirements.txt
cmake -S . -B build-docs -DDECLIB_BUILD_LIBRARY=OFF -DDECLIB_BUILD_DOCS=ON
cmake --build build-docs --target docs        # output in build-docs/docs/html
```

Set `DECLIB_DOCS_OFFLINE=1` to build without network access (skips intersphinx).

## Contributing

See [`docs/developer/contributing.rst`](docs/developer/contributing.rst) and
[`docs/developer/testing.rst`](docs/developer/testing.rst). Coding agents
should read [`AGENTS.md`](AGENTS.md) first. [`TODO.md`](TODO.md) lists what is
still to be done.
