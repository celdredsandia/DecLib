# Plan: differentiable operators

**Finished (2026-12-16).** Every step of section N is done; this file is
kept as the record of the design. What is left is in `TODO.md`
("Differentiable operators").

This file is a plan, not documentation. It describes how DecLib++'s
operators (`LinearOperator`, `BilinearOperator`, `NonlinearOperator`,
`NaryOperator`, `ComposedOperator` and its `Expr` graphs, `Functional`)
become differentiable to first and second order, in forward (tangent) and
reverse (adjoint) mode, so that a time-stepping library on top of it can
compute adjoints, tangent linear models and Hessian-vector products. The
first user is GEMINA-DEC, whose side of the work is its adjoints plan
(pull request 33 of that repository). The method follows Zhang,
Constantinescu and Smith, "PETSc TSAdjoint: a discrete adjoint ODE solver
for first-order and second-order sensitivity analysis" (OSTI 1885149,
arXiv:1912.07696), called "the report" below.

**Status (2026-12-13).** Chris reviewed the plan and decided every open
question; section P records the decisions. Two of them change the first
version of the plan: solvers are not differentiated and there are no
solver nodes in graphs (section I), and boundary data and essential data
are differentiable inputs (section G.2). Since the first version was
written, a large part of it has landed on `main` through other work
(derivative graphs, composed functionals, bilinear transposes, exact
Jacobians of the reconstruction weights); section B lists it, and the
order of work in section N covers only what is left.

**Progress.** Step 1 (exactness and checks) is done: `DerivativeQuality`,
`differentiability()` on every operator class, `derivative_quality()` of
graphs and functionals, the `Piecewise` kind (interior products in the form
and, with the sign switch on pencils, in the velocity; Lie derivatives
including cut cells; abs, min, max), the derivative operators of
`ComposedOperator`, `check_adjoint`, `check_second_derivative`,
`check_bilinear_contract` and `docs/user-guide/differentiation.rst`. Found
on the way: `derivative_in_form` holds a domain-mean epsilon fixed, which is
not the derivative of any branch, so schemes with `EpsilonScale::DomainMean`
(the WENO3/WENO5 presets, and the WENO5 fallback of MP5 and PPM next to
walls) report `Approximate`, not `Piecewise`.

Step 2 (second derivatives of the remaining nodes) is done:
`has_second_derivative()`, `apply_second_derivative()` and
`apply_second_derivative_transpose()` on `NonlinearOperator` (forms and
multi-forms) and per pair of inputs on `NaryOperator`, so the Jacobian
nodes of derivative graphs are differentiable; `abs`, `min` and `max` with
their active-branch second derivatives (through the new pointwise `sign`
and `step`), `atan2` and powers of two forms as expressions;
`ComposedOperator::apply_second_derivative(_transpose)`;
`ComposedFunctional::hessian_action` and `hessian_covector`;
`InnerProduct::riesz`; Python subclasses twice differentiable and a Python
`NaryOperator`; the caches of section D; second derivatives in
`check_nonlinear_contract`. Two choices differ from the text below. The
composite operators (`LieDerivative`, operators made from composed graphs,
`PointwiseMap`) get their second derivatives from the derivative operators
of their own graph instead of being inlined: a Lie derivative refreshes its
velocity and reference state before each use, which an inlined copy would
skip. And the local Jacobian of a Jacobian node is kept while the ids and
states of the vectors of its point are unchanged, so Jacobians that copy
their point (Python ones, `diagonal`) stay right. The exponent derivative
of `pow`, `x^y log x`, is NaN at `x = 0`, where the kernel's first
derivative takes 0.

Step 3 runs as four pull requests (3a to 3d). 3a (the frozen extrusion
node) is done: `InteriorProduct::frozen_extrusion()` gives
`E(s, omega; w, beta)` and its two transposes (in the velocity and in the
form) as `NaryOperator`s with derivatives in all four inputs and second
derivatives in every pair but `(omega, omega)`, on new kernel weight modes
that contract the derivative of the weights with a form or apply it to
one; `frozen_apply` of `linearization()`, of `approximate_jacobian_left()`
with the sign switch and of their pairing adjoints lowers to these nodes,
keeping its Picard linearization under `Approximate`. Two choices: the
lowered node reads the coefficient expressions directly instead of copying
them into the held forms (code that applies the held operator outside the
graph no longer sees the graph's coefficients), and the weight derivative
in `omega` exists on pencils only (blocks in 3c).

3b (the complete velocity derivative and the TRiSK nodes) is done:
`approximate_jacobian_left()` of the interior product is matrix-free with a
matrix-free transpose (assembled on request), and with a smooth switch it
adds the derivative of the switch at every target of the product
correction, so it is `exact_jacobian_left()` on pencils without a face
bound, reference state or mixing ratio. The frozen extrusion node has the
exact derivative in its side `s` under a smooth switch (new kernel modes for
the derivative in the side and its transposes in the side, the velocity and
the form), with the second derivatives of `(s, w)` and `(s, beta)`.
`TriskQ::node()` takes the velocity as an input and `MassFluxRatio::node()`
the mass and the flux (a flux part and a gradient part on straight
1-forms), with the derivatives of section J's report; `mass_derivative()`
also takes a straight form. Three choices: the velocity samples of the
velocity derivative use the stencils of the value at the point (those with
exterior values where the point has them), so it is the derivative in the
owned values of the velocity; the TRiSK nodes hold their operators on forms
of their own and copy the inputs in (the helper `frozen_apply` used, now
shared), reading the owned values and not the boundary values of the copied
inputs; and the approximate derivatives of the nodes freeze the velocity
of `Q` and the flux of the ratio.

3c (second derivatives of the weights) is done on pencils: the kernel's
`Dual` takes a number type, and a `Dual` over `Dual<1>` carries the
derivative along a first direction in its inner part, so forward mode over
forward mode through the same templated reconstructions gives the second
derivative of the weights contracted with a form or applied to a direction
(new kernel weight modes), and the Hessian of the face densities (the
second derivative of `derivative_in_form()`). The frozen extrusion node has
second derivatives in every pair: `(omega, omega)`, and with a smooth
switch `(s, s)` (`theta''`) and `(s, omega)`. `BilinearOperator` declares
second derivatives per pair of arguments; `InteriorProduct` gives them
through the node, so interior-product nodes of graphs and Lie derivatives
with WENO or TENO (their cut-cell nodes on bounded grids included) are
twice differentiable. Two choices: the pairs with the vector field read no
exterior values of the forms (a `TypeError` for a vector field or form
with exterior values, which 4c keeps), while `(alpha, alpha)` is the Hessian with the exterior
values as data; and the weight derivatives in `omega` on block,
directional and sector stencils (first and second) are a separate pull
request after this one.

3c on blocks is done: the block, directional and sector weights are
functions of a few inputs (indicators, quadratic forms of the candidates'
coefficients; slopes and the density of the cell, linear), so the kernel
differentiates them by forward mode over forward mode in those inputs and
chains to the densities through the inputs' gradients and Hessians (the
Barth-Jespersen block limiter through its factor at the active vertex).
The node's derivative in `omega` and every second derivative run on all
stencils; with the sign switch the side is piecewise constant on blocks too
(`piecewise_jacobian_left()` of the interior product and the node's
derivative in `s`). Left: the derivative in `s` of a smooth switch on
blocks (the block correction reads the switch at the face only).

3d runs as three pull requests (decided): 3d-1 face bounds on pencils, also
with an offset reference; 3d-2 mixing ratios on pencils, with the carrier
as a node input; 3d-3 both on blocks. 3d-1 is done: the limiters are
templates on the number type, and the weight modes differentiate the
bounded values of the targets and the clip `theta` of the product
correction (a second-order dual number over the targets' values, the
upwind density and the side velocities). `theta` reads the side velocities,
so with a face bound the node's derivative in `s` under the sign switch is
not zero but that of the active branch of the clip, with second
derivatives in every pair; `approximate_jacobian_left()` adds it, and
`derivative_in_form()` covers the offset reference whose limiter reads it.
Two choices: a value the limiter holds at a bound (to round-off) counts as
that bound, so that a correction between targets held at the same bound is
zero rather than round-off that switches `theta` between 0 and 1; and with
an offset reference only the first derivatives (the node refuses reference
states, as before). A smooth switch with a face bound has no derivative in
`s`.

3d-2 is done: with a mixing ratio the frozen extrusion node takes the
carrier as a fifth input, `E(s, omega; w, beta; rho)`, and
`InteriorProduct::with_carrier(X, alpha, rho)` puts `i_X alpha` in a
graph with the carrier as an input. Every first and second derivative of
the node and of its transposes is a gradient of a derivative of the
trilinear scalar `<y, E>` along at most two directions in
`(s, omega, rho)`, which one kernel operation computes face by face by
forward mode over forward mode (a dual number over the 30 densities of a
face's targets, or over a direction for the forward derivatives) through
the templated reconstructions, the carrier's face bound, the ratio
interval and its clip, and the clips of the product correction. The
interior product's Jacobians and second derivatives in `X` and `alpha`
come from the node with the carrier fixed. Three choices: values the
limiters hold at a bound count as that bound (the carrier's face value,
a clipped face ratio, the carrier's clipped flux), now in the value path
too; the mixing ratio's derivatives need the fourth-order product
correction at most (none with velocity order 6 without a face bound); and
the kernel is the simple one (one 30-entry dual number per face), with a
two-stage chain left as an optimization.

3d-3 is done: a face bound (without a reference state) and a mixing ratio
on block, directional and sector stencils go through the same node
(`InteriorKernel::apply_limited_derivative`, the former mixing-ratio
operation; with a face bound alone the node has four inputs). On blocks
the limiters read only a few numbers of the unlimited reconstructions (the
face value, the product derivatives, the upwind density; the carrier's
same and the pencil cells of the ratio interval), so the limiter is one
templated function of those numbers and the side velocities
(`block_limit`), giving the limited plan as coefficients on the unlimited
weights, the product weights and the upwind cell. The value path now
evaluates the same function (values at a clip snapped to its bound); the
derivatives differentiate it by forward mode over forward mode in those
numbers and chain to the densities through the block weight modes (one
unlimited reconstruction per mode and face). A face bound with an offset
reference on blocks still refuses derivatives. Step 4 is done below;
steps 5-6 are left.

Step 4 runs as three pull requests (decided): 4a the data parts of
tangents and covectors, the exterior derivatives, the diagonal stars and
traces, the essential-data leaf, `constrained_residual` and the contract;
4b the other stars, the cups and the TRiSK operators; 4c exterior values
in the transport kernels and `impose_inflow`. 4a is done. `Form` has
`add_data`, `scale_data`, `data_dot` and `clear_data`; every cell outside
the domain is owned by one rank, and transposes sum the copies (periodic
images, other ranks) into the owner and give each copy the sum, so
`data_dot` counts each cell once. The corners beyond two walls, which
`set_boundary_values` derives from the faces and owned values, are
recorded as linear terms and transposed. Value semantics do not change
(combinations and `axpy` drop data); derivative sums (Jacobian sweeps,
the composite linear operators, a `DataSum` node in `tangent` and
`adjoint` graphs where a term may carry data) add data parts.
`with_boundary_values` and `with_exterior_values` are linear in both
inputs, `with_natural_values` affine (new `NaryOperator::is_affine`), so a
graph whose data are parameters is `Structure::Affine` (it was `Linear`;
`LinearProblem` now moves the data to the right-hand side). Every
operator states the data it reads and writes (`LinearOperator`:
`reads_boundary_data`, `reads_exterior_values`, `writes_boundary_data`,
`writes_exterior_values`, `has_data_transpose`; `reads_data`,
`writes_data`, `has_data_derivative` on the other kinds), and the linear
contract checks it with a probe and runs the dot test with the data parts.
Data that depend on a leaf and reach an operator without a derivative in
them make `tangent`, `adjoint` and the exact and piecewise Jacobians throw
`TypeError` naming it; `Approximate` freezes them. `ComposedOperator::apply`
copies the data of an output node into the result (adjoint graphs return
their data parts). `essential_data(V)` and `constrained_residual(G, x, g)`
(also in Python) are in `boundary_nodes.hpp`.

4b is done. The flags are exact now: the Hodge stars read natural data
where wall columns do (the sparse Galerkin and MGD stars from dual forms,
assembled and matrix-free, and the cross-paired stars that apply them;
the inverse direction reads its result's data, which the solve holds
fixed) and the forward cross-paired collocation star writes them; cup
kernels find the arguments they read outside the domain from their terms;
`TriskW` and `TriskQ` read the slot columns, and `TriskQ` the boundary data
of `q` that its edge values and Kelvin wall rule reach. Each has a
transpose with the data parts. Writers that derive the corners beyond two
walls from the faces and owned values (the cups with `Trace`) read the
covector through the transpose of that derivation
(`written_data_covector`). The bilinear products and the `TriskQ` node
state `has_data_derivative`. New contracts: the dual-sourced stars and the
wedge on dual-hosted forms; data-leaf tests through each operator.

4c is done. Exterior values also live on cells inside the domain (cut
dual cells, primal cells in a boundary plane), so the data algebra of
exterior values (`add_data`, `scale_data`, `data_dot`, the folds) runs
over those exterior cells, which 4a left out. The extrusion kernels carry
the exterior values of a direction where the point has them: the frozen
gathers add the exterior terms of each slot (one emitter that the density
of a slot is now built on), the transposes write the exterior part of the
covector, and the velocity samples beside the walls read those of the
vector field; the transposes into the velocity also return its natural
data (the velocity at wall faces), which the stencils always read. The
layout (which cells a sample reads) follows the point. The frozen node
samples the velocity of `w` on the stencils of `s`, so
`E(X, alpha; X, alpha) = i_X alpha` with exterior values too. The cut-cell
inflow pieces of the boundary fluxes (`DualFluxDivergence`) are a linear
operator in the inflow data added to the Lie derivative's Jacobian, the
skew-symmetric Lie derivative's SAT term and `impose_inflow` are linear in
the exterior values on the cells of the boundary planes, and
`LocalDerivative` now polices the data of the point inputs of second
derivatives. Pencil stencils only: block stencils, mixing ratios,
reference states and face bounds keep their derivatives in owned values
(`TypeError` when data that depend on a leaf reach them; `Approximate`
freezes them), as do the cut-cell interior derivative of `k < n` forms,
the adjoint interior product, the pairs with the vector field of the
second derivatives and the lowering of linearizations with exterior
values. An exactly bilinear node that reads the data of a slot is
differentiated through its local derivative (the layout must follow the
point, not the direction), and `as_linear()` gives data transposes only
for graphs that read no exterior values. Step 4 is complete.

Step 5 runs as two pull requests (decided): 5a the material star and
mass with the coefficient as an input, 5b `GlobalSpace` scalars. 5a is
done: `MaterialHodgeStar` (and `material_mass`) is a two-input node
`(c, x) -> star_{w(c)} x` for the diagonal star, every diamond average,
series and reading, scalar and diagonal-tensor coefficients hosted on
either complex (as `Material::from_form` reads them), reciprocals,
rectilinear and orthogonal mapped geometries. Each owned pair keeps its
quadrature samples (weights, `|det J|`, the coefficient values each
interpolates), and the pair weight is a template over the number type, so
forward dual numbers give the directional derivative, the per-dof
gradient (for the matrix-free transposes and the COO assembly in `c`) and
second derivatives; no new pointwise node was needed. The node is linear
in `x`, bilinear for the point and arithmetic averages without reciprocal.
Full tensors, other star schemes and coefficients on a coarser mesh stay
in `TODO.md`.

5b is done: `GlobalSpace(M, k)` is a `FormSpace` of `k` numbers on a
`DMShell` (the global vector on rank 0, the local vector with every value
on every rank: global to local broadcasts, local to global with
`ADD_VALUES` sums on rank 0), its own dual space, with the Euclidean
pairing and inner product; it joins `MultiFormSpace`, and its forms are
arguments and parameters of graphs. `component(c, j)` is the scalar leaf
`pair(c, e_j)`, so the existing scalar-scales-form node carries the
numbers into graphs; that node got second derivatives in every pair. The
operators of the complex refuse a global space (`TypeError`). Writes must
be collective (a rank-0-only write changes the vector's state on rank 0
only, and the refresh of the local vector would then hang). Outputs in a
global space (packing scalars into a form) are left in `TODO.md`. Step 5
is complete.

Step 6 runs as two pull requests (decided): 6a the benchmark, Newton
against Picard and the transpose kernels the benchmark singles out; 6b the
worked example, the end-to-end gradient tests of section M and this file
marked finished. 6a is done: `benchmarks/derivative_benchmark` (results in
`differentiation.rst`, "Cost of derivatives"). Tangents and adjoints cost
1–5 evaluations, second-order adjoints up to about 22 (limited
reconstructions), Jacobian assemblies 2–28. The partial transposes of the
bilinear operators apply matrix-free at 1–3 times the forward partial
application, so **no direct transpose kernels are needed**: what the
benchmark singled out instead was the assembly of the Jacobian of an
adjoint graph, whose second-derivative and partial-transpose nodes
assembled column by column (3,000–33,000 evaluations); they now assemble by
coloring in the pattern of their dependencies (10–700). The material
star's gradient in the coefficient re-evaluated the pair weight once per
coefficient value; it now takes the derivatives in the sample values in one
pass (about 30 times faster; second-order adjoints 28 -> 8 evaluations).
`JacobianMode::Piecewise` gives Newton with the active-branch Jacobian
(Python `"piecewise"`): for a backward Euler step of WENO5-Z advection at
CFL 2 it takes 13 steps against Picard's 24 and is faster than Picard and
Jacobian-free Newton–Krylov; for limiters it is the Picard operator; TENO's
sharp cutoff makes the residual jump and no method converges below the
jumps. Found on the way: a refill that grows a matrix's pattern in place
(MatCopy or MatAXPY with another pattern, an upwind side that flipped) can
keep PETSc's nonzero state, so products reused a stale symbolic phase (a
Kokkos crash) and preconditioners a stale symbolic factorization (wrong
direct solves, also before this step); products now compare a signature of
the pattern, and the solvers make the preconditioner and its inner solvers
redo their symbolic phase when a refill changes it.

6b is done: `tests/test_end_to_end_gradients.cpp` checks gradients of a
steady problem `-div(c grad u) + u^3 = f` (coefficient control through
`MaterialHodgeStar`, boundary-data control through `with_essential_values`
with the data as a leaf; 1D and 2D, periodic and bounded) and of explicit
and implicit time loops against central differences of the whole solve
(relative errors up to 3e-8) and the two loops against each other (their
difference falls by two when the step halves). The adjoint is that of the
converged residual, as section I says: `solve_transpose` on the residual
graph's Jacobian, then one reverse sweep in every input. On a bounded grid
with a coefficient control, the constrained residual is written out by
hand (`constrained_residual` takes an operator of `u` alone). The worked
example `examples/inverse_coefficient` (C++ and Python) recovers a
diffusion coefficient by L-BFGS in the `L2` inner product (`riesz`): the
gradient matches a central difference to 1.5e-9, the misfit falls 500
times and the coefficient error 8 times in 40 iterations (4 s).
`differentiation.rst` has "Adjoints of solved problems" (tangent and
adjoint of a solved residual, nested solves as coupled systems, essential
data controls, the worked example). Found on the way: a second
`KSPSolveTranspose` after refactoring a Kokkos matrix with ILU or LU
crashes in PETSc 3.26 (the transposed factor's row offsets are not zeroed
again), so `solve_transpose` uses the assembled transpose for Kokkos and
nest types, as on PETSc 3.22.

Forms and multi-forms are treated alike by operators and solvers now
(`MultiOperator` is a `LinearOperator`, a `NonlinearOperator` takes forms
or multi-forms), so everything below holds for both without separate
interfaces.

PDE-constrained optimization is a later piece of work in GEMINA-DEC. This
plan does not design it, but section K lists what it will need from here
so that nothing built now is in its way. When the work is done this file
stays in `plans/`, marked finished, and `TODO.md` keeps what remains.

Contents

- A. What the report does, and what it asks of the spatial operators
- B. What exists now, and what is missing
- C. The derivative products and their conventions
- D. Derivatives of a graph are graphs
- E. Second derivatives of the remaining nodes
- F. Transport kernels: upwind sides and nonlinear weights
- G. What can be differentiated against
- H. Functionals
- I. Solvers are not differentiated
- J. Exactness, and how it is reported and tested
- K. What optimization will need later
- L. Fit with the stencil DSL
- M. Python, documentation, tests
- N. Order of work
- O. What GEMINA-DEC relies on
- P. Decisions

---

## A. What the report does, and what it asks of the spatial operators

The report differentiates the time-stepping algorithm, not the continuous
equations ("discretize, then differentiate"). For a step map
`u_{n+1} = N(u_n, p)` and a cost `psi(u_N, p)`:

- **Tangent linear model:** `S_{n+1} = N_u S_n + N_p`, forward in time
  (its equations 2.7–2.8, and 2.18 for the theta method). One run per
  input direction.
- **Adjoint:** `lambda_N = psi_u^T`, `lambda_n = N_u^T lambda_{n+1}`,
  `mu_n = mu_{n+1} + N_p^T lambda_{n+1}`, backward in time (2.6, 2.14–2.17).
  One run gives the whole gradient: `d psi / d u_0 = lambda_0`,
  `d psi / d p = mu_0 + psi_p`.
- **Second-order adjoint** (forward over reverse, 2.9–2.11): with the
  tangent `du_n` of a direction `v`,
  `dlambda_n = N_u^T dlambda_{n+1} + (N_uu[du_n] + N_up[dp])^T lambda_{n+1}`,
  which gives a Hessian-vector product at the cost of a few runs, whatever
  the number of inputs.
- **Integral costs** `int r(t, u, p) dt` by augmenting the state with the
  integral (2.12), and **checkpointing** of the forward trajectory for the
  backward run.

The time stepping, the trajectory and the cost functionals live in
GEMINA-DEC (DecLib++ never wraps `TS`). What the report asks of the user,
its Table 1 callbacks, is what DecLib++ must provide for any operator a
model is built from:

| The report's callback (PETSc name) | Here |
|---|---|
| right-hand side `f` | `apply` |
| Jacobian `f_u` and its transpose (`TSSetRHSJacobian`) | tangent and adjoint products with respect to arguments (C.1, C.2) |
| parameter Jacobian `f_p` (`TSSetRHSJacobianP`) | the same products with respect to parameter leaves, boundary data included (G) |
| vector-Hessian-vector products `F_UU`, `F_UP`, `F_PU`, `F_PP` (`TSSetRHSHessianProduct`) | the second-order adjoint product (C.3), whose blocks they are |
| cost integrand `r` with `r_u`, `r_p`, and `psi` with its derivatives | composed functionals (H) |
| solves with `M - h theta f_u` and its transpose (implicit methods) | `LinearSolver::solve` and `solve_transpose` on a problem the integrator builds from the derivative graphs (I); nothing new in the solvers |

The report notes that the second-order adjoint system has the matrix of the
first-order one, so the same solver and preconditioner serve both. That
holds here because the integrator owns one linear problem per stage.

## B. What exists now, and what is missing

On `main`, by the capability contract (`AGENTS.md`) and the work merged
since this plan was first written:

- **First-order products of every operator.** A matrix-free
  `apply_transpose` and `pairing_adjoint` on every `LinearOperator`;
  `jacobian`, `apply_jacobian`, `apply_jacobian_transpose` on every
  `NonlinearOperator`; `fix_left`, `fix_right` and the exact and
  approximate partial Jacobians of a `BilinearOperator`. The TRiSK
  operators and the cup products of twisted forms (`TriskR`, `TriskW`,
  `TriskPhi`, `TriskQ`, `KineticEnergy`, `MassFlux`, `MassFluxRatio`,
  `AdjointCup`, `WhitneyCup`) are in the contract tests.
- **Derivative graphs.** `tangent(outputs, {{leaf, direction}, ...}, kind)`
  and `adjoint(outputs, weights, leaves, kind)` return the derivatives of
  expressions as expressions, with respect to any leaf (argument or
  parameter), sharing the nodes of the outputs. They can be put into other
  graphs and differentiated again: linear and bilinear nodes, linear
  combinations and the built-in pointwise and value-wise functions to any
  order. `NaryOperator` is a node of any number of inputs with a partial
  derivative per input.
- **Partial transposes of bilinear operators.** `transpose_left(B)` and
  `transpose_right(B)` are `BilinearOperator`s, so an exactly bilinear
  operator is differentiable to any order.
- **Scalars and functionals.** `ScalarExpr` (`pair`, `inner`, `integral`,
  their boundary versions, sums, reductions), `ComposedFunctional` with
  value, gradient as a dual form or as a coefficient covector,
  `covector_expression()` and `gradient_expression()`. The Jacobian of the
  covector expression is the Hessian.
- **Exact derivatives of the reconstruction weights, first order.** The
  pencil and block kernels of the extrusion are templated on their scalar
  type and run with `ad::Dual<N>`; `InteriorProduct::derivative_in_form()`
  is the exact Jacobian in the form for the differentiable weight rules
  and the derivative of the active branch for the piecewise-smooth ones.
- **Frozen-coefficient nodes.** `frozen_apply(T, coefficients, w)` applies
  a linear operator whose coefficients are forms computed by the graph
  (what a bracket with a frozen transport writes). Its coefficients have
  no derivative.
- **Boundary data nodes.** `with_boundary_values`, `with_exterior_values`,
  `with_natural_values`, `with_essential_values`, `impose_inflow`.
  Essential values are owned values and `with_essential_values(x, g)` is
  linear in both inputs; natural data and exterior values have no
  derivative in the data.
- **Checks.** `ComposedOperator::check_jacobian` and
  `ComposedFunctional::check_gradient` (Taylor tests); the contract tests
  compare actions, transposes and assembled matrices.

What is missing, and what this plan adds:

1. **Second derivatives of every node that is not multilinear or a
   built-in pointwise function**: nonlinear operators (the Lie derivative
   with nonlinear weights, user operators), `NaryOperator`s, `abs`, `min`,
   `max`, `atan2`, powers of two forms. A derivative graph through one of
   them can be differentiated once; its Jacobian drops those terms
   (section E).
2. **The transport kernels beyond first order in the form** (section F):
   the derivative in the velocity is an assembled matrix that leaves terms
   out; there is no second derivative of the weights; the coefficients of a
   frozen transport have no derivative; face bounds, mixing ratios without
   a ratio reference and limiters that read a reference state have no
   derivative in the form at all.
3. **Derivatives in boundary data** (natural data, exterior values), and
   essential data as an input of a residual the way the problems apply
   them (section G.2).
4. **Coefficients inside operators** (the material of a Hodge star) and
   **scalar parameters** as leaves (sections G.3, G.4).
5. **A report of exactness with more than two values**, so that the
   derivative of the active branch of a piecewise-smooth scheme can be
   asked for by name and a sensitivity run can say what it computed
   (section J).
6. **Checks** of adjoints (dot-product test) and of second derivatives as
   public functions and in the contract tests (section J).

## C. The derivative products and their conventions

For a map `G : X -> Y` between (products of) form spaces, at a point `x`:

1. **Tangent** (forward mode): `ydot = DG(x) xdot`.
2. **Adjoint** (reverse mode): `xbar = DG(x)^T ybar`.
3. **Second-order adjoint** (forward over reverse):
   `xbardot = DG(x)^T ybardot + (D^2 G(x)[xdot])^T ybar`,
   the derivative of the adjoint product along `(xdot, ybardot)`. Its
   second term is the report's vector-Hessian-vector product; with inputs
   `(u, p)` its blocks are `F_UU`, `F_UP`, `F_PU`, `F_PP`.

The second-order tangent `D^2 G(x)[xdot_1, xdot_2]` (forward over forward)
comes from the same rules; it is what a Taylor test of the tangent uses.

Conventions:

- **Covectors are coefficient vectors** (decided, P.9). `^T` is the
  algebraic transpose of the coefficient matrix, as `apply_transpose`,
  `apply_jacobian_transpose` and `adjoint()` are today: `ybar` is stored as
  a form of `range()`, `xbar` as a form of `domain()`. This is what a time
  integrator that works on whole-state vectors needs.
  `ComposedFunctional` gives both the covector and the dual-space
  gradient; converting between them is the pairing's sign pattern, and a
  Riesz representative is a solve with a mass matrix.
- **Boundary data.** A tangent or a covector carries the same data as the
  value it belongs to: owned values, and where the value has them natural
  boundary data and exterior values (section G.2). Without data in the
  list of leaves nothing changes: tangents and covectors act on owned
  values, as every matrix of the library does.
- **Essential conditions.** Essential values are owned values. A model
  that prescribes them writes `with_essential_values(x, g)`; the tangent
  and the adjoint in `g` are those of that node.
- **MPI and Kokkos.** Every product is matrix-free and collective. An
  adjoint kernel scatters with atomics and sums ghost contributions with
  `DMLocalToGlobal(..., ADD_VALUES, ...)`, as the contract asks.

## D. Derivatives of a graph are graphs

Decided (P.1) and on `main`: differentiation is a transformation of the
`Expr` graph.

```cpp
auto a = Expr::argument(V);
auto X = Expr::parameter(flux);                  // any leaf can be differentiated against
Expr y = (*d1)((*ip0)(X, a)) + (*ip1)(X, (*d0)(a));

Expr t                = tangent(y, {{a, da}, {X, dX}});   // DG[da, dX]
std::vector<Expr> bar = adjoint(y, ybar, {a, X});         // (DG)^T ybar per leaf
Expr s                = tangent(bar[0], {{a, da}, {ybar, dybar}});   // the product C.3 for a
```

- The transformed graph shares the nodes of the original one. A
  multi-output operator of `{G, tangent of G}` or `{G, adjoint of G}`
  evaluates each shared node once, which is what a time step that needs
  the value and a derivative uses.
- Second order is `adjoint` then `tangent` (or the reverse; the two must
  agree, and that is tested). A tendency that contains a gradient or an
  adjoint is differentiated like any other graph.
- The transformations take a `Linearization` kind, like `jacobian()`:
  with `Approximate`, nodes use their approximate rules, which gives for
  instance the frozen-weights (Picard) adjoint on request. Section J adds
  the kind `Piecewise`.
- **Existing Jacobian objects stay.** `jacobian()`, its stable slots, its
  assembly through the operator algebra and its use by `NonlinearSolver`
  do not change. The graphs build what the solvers consume: a residual, its
  Jacobian, and, for an adjoint, the transposed Jacobian.

Left to do here:

- **Conveniences on `ComposedOperator`**: `tangent_operator(leaves)`,
  `adjoint_operator(leaves)` and `second_order_adjoint_operator(leaves)`
  build and cache the composed operators of the transformed graphs, with
  the arguments of `G` followed by the directions or covectors, so a caller
  does not assemble the argument lists by hand.
- **A leaf held by an operator.** A form that `fix_left`, `fix_right`,
  `diagonal(d)` or a Jacobian holds by reference is not a leaf. A model
  that wants a derivative in it writes the node instead (`(*B)(X, a)`
  rather than `B->fix_left(X)`), or `frozen_apply` when the operator must
  be frozen. The first version of this plan unrolled the operator algebra
  into graphs (`LinearOperator::expression()`) so that a problem set up
  with the algebra could be differentiated through its solve; with solvers
  not differentiated (section I) that has no use and is dropped.
- **Composite library operators give their graph.** `LieDerivative`,
  `SkewLieDerivative`, the derived operators and the TRiSK composites that
  are graphs inside are inlined when they are used as a node of a
  derivative graph, so their second derivatives come from the nodes they
  are made of and they need no second-derivative code of their own.
- **Caching.** A Jacobian node of a derivative graph rebuilds its local
  Jacobian at every application, and a gradient builds the linearizer of
  its form graph afresh (both in `TODO.md`); a time loop that applies the
  same derivative graph every step needs them kept per point and state.

## E. Second derivatives of the remaining nodes

For a node `y = f(x_1, ..., x_k)` the transformations need, per input `j`:
the tangent term `d_j f(x)[xdot_j]`, the adjoint term `d_j f(x)^T ybar`, and
both again as nodes that can be differentiated.

| Node | Order available now | After this plan |
|---|---|---|
| argument, parameter, constant, linear combination | any | any |
| `LinearOperator` | any | any |
| exactly bilinear operator, with its partial transposes | any | any |
| built-in pointwise and value-wise functions, products, quotients | any | any |
| custom functors on values with `f'` and `f''` | 2 | 2 |
| `atan2`, powers of two forms | 1 | any (they are smooth; written as pointwise expressions like the others) |
| `abs`, `min`, `max` | 1 | 2, active branch (the second derivative is zero away from the kink) |
| `NonlinearOperator`, `NaryOperator` | 1 | what the operator declares |
| frozen extrusion and its weights (section F) | 1 in the form | 2 |

**Nonlinear operators.** `NonlinearOperator` gets
`apply_second_derivative(x, v1, v2, y)` (`D^2 F(x)[v1, v2]`) and
`apply_second_derivative_transpose(x, v, w, z)` (`(D^2 F(x)[v])^T w`), on
forms and on multi-forms, and `NaryOperator` the same per pair of inputs.
The Jacobian nodes that `tangent()` and `adjoint()` create use them, so
those nodes become differentiable and the Jacobian of a derivative graph
through them is complete. The defaults throw `TypeError` when a
transformation that needs them is built, naming the operator.
`differentiability()` says to what order and how exactly (section J).
Highest order (decided, P.2): second order for everything differentiable,
third only where it is free (multilinear nodes and pointwise chains).

**Matrix-free partial transposes.** The fixed-weight operator of a
bilinear transpose (`transpose_left(B)->fix_right(w)`) assembles by
coloring now, several dozen applications for a wedge. The cup product and
its pairing adjoint, the Whitney product, the centered extrusion and the
fiber products get direct kernels where the benchmark of section M shows
the coloring in a time loop.

**Python-defined operators** (decided, P.13) are once differentiable
through the methods they have now, and twice if the subclass implements
the two second-derivative methods. `NaryOperator` gets its Python subclass
adapter here.

## F. Transport kernels: upwind sides and nonlinear weights

The extrusion interior product is bilinear only with the centered
reconstruction. Its other variants read two more things from their inputs:
the upwind side from the vector field, and the nonlinear weights (WENO,
TENO, limiters, face bounds) from the form. Every operator built on it is
a partial evaluation of one kernel with those two roles made explicit:

```
E(s, omega; w, beta)     the extrusion of beta by w, with the upwind side read
                         from s and the reconstruction weights from omega

i_X alpha                             = E(X, alpha; X, alpha)
linearization(X, alpha) beta          = E(X, alpha; X, beta)       (Picard)
approximate_jacobian_left(X, alpha) w = E(X, alpha; w, alpha)      (plus the switch term)
derivative_in_form(X, alpha) beta     = E(X, alpha; X, beta) + d_omega E(X, alpha; X, alpha)[beta]
```

`E` is bilinear in `(w, beta)`. In `s` it is piecewise constant (sharp
switch) or smooth (`UpwindSwitch`); in `omega` it is as smooth as the
weight rule. The first-order pieces in the form exist (section B). Left to
do:

- **`E` as a node.** `InteriorProduct::frozen_extrusion()` gives `E` as an
  `NaryOperator` of its four inputs, with the partial applications in
  `(w, beta)` as its exact derivatives there and the weight derivative in
  `omega`. `frozen_apply` on a linearization of an interior product lowers
  to it, so the coefficients of a frozen transport get their derivative: a
  model that freezes sides and weights at one point and applies the result
  to another (GEMINA-DEC's brackets, any Picard iteration) stays
  differentiable in the frozen point, and an implicit Lie–Poisson scheme
  gets a Newton linearization instead of a Picard one.
- **The derivative in the velocity, complete and matrix-free.**
  `approximate_jacobian_left` is an assembled matrix and leaves terms out
  (its documentation names the derivative of the smooth switch in the
  fourth-order product term of velocity interpolation of order 4 or 6). It
  gets a kernel with a transposed scatter form and the missing terms, and
  is then the exact derivative with a smooth switch and the active-branch
  derivative with a sharp one. `TriskQ` and `MassFluxRatio` have the
  derivatives in their frozen inputs already (`velocity_derivative()`,
  `mass_derivative()`); they report them through section J and enter
  graphs as nodes with those derivatives.
- **Second derivatives of the weights.** A second-order dual type
  contracted with a direction gives `(d^2 lam / d v^2)[vdot]` over the
  stencil in the same templated kernels (decided, P.3: the in-house
  `declib::ad` scalar, hand-derived formulas allowed later for a rule
  where it measures too slow). No third derivative of the weights is ever
  needed: a tendency uses `E` and its partial transposes (order 0 in `s`
  and `omega`), its Jacobian the first derivative of the weights, its
  second-order adjoint the second.
- **Rules that are only piecewise smooth** (decided, P.4): the sharp
  upwind switch, sharp or adaptive TENO cutoffs, the limiters, the MP
  clip, THINC-BVD, the domain-mean epsilon, `abs`, `min`, `max` give the
  derivative of their active branch, reported as `Piecewise` (section J).
  The smooth variants (`UpwindSwitch`, the smooth TENO cutoff, a fixed
  epsilon) are the way to get `Exact`.
- **The cases that still refuse a derivative in the form**: face bounds,
  mixing ratios without a ratio reference, and limiters that read a
  reference state. They get their active-branch derivative, with the
  carrier and the bounds as further frozen inputs of `E`.
- Block and directional stencils on mapped geometries go through the same
  node; their weight rules are differentiated the same way.

## G. What can be differentiated against

1. **Arguments and parameter forms** (decided, P.5: any leaf, no new leaf
   kind). On `main`. That covers initial states, forcing fields,
   prescribed velocities and coefficient fields that enter as forms.

2. **Boundary data and essential data** (decided, P.8: in this plan).

   *Essential data.* `with_essential_values(x, g)` is `P x + (I - P) g`
   with exact derivatives in both, so essential data are a leaf already
   wherever a graph applies them with the node. Two things are added. The
   one-argument `with_essential_values(x)` reads the conditions of the
   space when the graph is built and makes a constant; it gets a variant
   that returns the data as a parameter leaf the caller can refill and
   differentiate against. And `constrained_residual(G, x, g)` builds the
   residual that `LinearProblem` and `NonlinearProblem` solve when the
   space has essential conditions (`G` at `with_essential_values(x, g)` on
   the free cells, `x - g` on the constrained ones) as one graph, so a
   model's adjoint differentiates the same residual its solver solved;
   a test checks that the two agree.

   *Natural data and exterior values.* A form with data is its owned
   values plus values on the extended dual boundary cells (natural data)
   or on the cells outside the domain (exterior values), and an operator
   that reads them is affine: `A x + L_A g`, with `L_A` the lift of the
   data through the operator. Today derivatives hold `A` only.

   - **Tangents carry data.** The tangent of `with_boundary_values(x, g)`
     is `with_boundary_values(xdot, gdot)`, and likewise for exterior
     values. A linear operator applied to a direction that carries data
     computes `A xdot + L_A gdot` with its ordinary `apply`; a Jacobian
     does the same with the data of its direction. Operators that write
     data (the stars that fill wall values, the TRiSK closures) write the
     data of the tangent.
   - **Covectors carry data.** The covector of a value with data has a
     part on the same boundary or exterior cells. A transposed kernel
     scatters over the stencil of the forward kernel, and what would land
     on the cells outside the domain is masked or dropped when the ghost
     contributions are summed; kept, those values are `L_A^T w`. Operators whose lift is a matrix (the natural-data columns
     of the Galerkin, MGD, collocation and boundary stars, the slot
     columns of `TriskW` and `TriskQ`) apply its transpose. The adjoint of
     `with_boundary_values(x, g)` then splits its covector: the owned part
     goes to `x`, the boundary part, a form of the boundary space, to `g`.
     `with_exterior_values(x, data)` returns the exterior part in the
     slots of a form of the space of `data`.
   - **Contract.** Every operator that reads data states it
     (`reads_boundary_data()`, `reads_exterior_values()`) and gives
     `apply_transpose` with the data part of the result; its dot-product
     test includes the data: `<A x + L_A g, w> = <x, A^T w> + <g, L_A^T w>`.
     An operator that reads data and has no such transpose reports `None`
     for that input, and a graph that asks for it throws `TypeError`
     naming the operator. Assembled matrices and the solvers keep the
     linear part in the owned values, as now.
   - **Nonlinear dependence on data.** The upwind and WENO extrusions read
     exterior values in their stencils (inflow), so the weight derivatives
     of section F include the exterior cells; `impose_inflow` gets its
     derivative in the inflow data. The radiation and port data of the
     TRiSK open boundaries become leaves when the closures become graph
     nodes (in `TODO.md`).
   - **Scalar leaves.** `boundary_pair` and `boundary_inner` already take
     forms of the boundary space, so a cost on boundary data or a
     regularization of a boundary control is a `ComposedFunctional`.

3. **Coefficients inside operators** (decided, P.7). A Hodge star with a
   material is linear in the form and, for the diagonal star, a known
   function of the material's coefficient field. `HodgeStar` and `mass`
   with a material get a two-argument form `(c, x) -> star_c x`, bilinear
   for the arithmetic average and a pointwise function of `c` composed
   with a bilinear kernel for the other averages, so materials
   (permittivity, permeability, conductivity, diffusivity) are
   differentiable inputs. The non-diagonal stars with materials follow
   later; `TODO.md` records them. The plan for learned expressions
   (pull request 109) needs the same material-as-expression node; the two
   share it, and whichever comes first builds it.

4. **Scalar parameters** (decided, P.6). A physical constant that scales
   a term is a `Scalar` baked into a combination node, and a `ScalarExpr`
   is computed from forms; neither is a leaf. `GlobalSpace(k)`, a space of
   `k` real numbers stored on rank 0 that behaves as a `FormSpace` in
   `MultiFormSpace`, `Expr` and the vector layout, makes scalars leaves
   like any other: a component of a `GlobalSpace` leaf is a `ScalarExpr`,
   `c * x` the existing scalar-scales-form node, its adjoint in `c` a
   global dot product. A set of controls that mixes fields and numbers is
   then one `MultiForm`, so one PETSc vector.

5. **Geometry** (shape derivatives, mesh coordinates) is out of scope.

## H. Functionals

Decided (P.11) and mostly on `main`: `ScalarExpr` and `ComposedFunctional`
give value, gradient, covector, and both as expressions; a Hamiltonian
written once as an expression gives its variational derivative, and the
Jacobian of its covector expression its second variation. Left to do:

- `hessian_action(x, v, out)` on `Functional` (default: `TypeError`) and on
  `ComposedFunctional` (the tangent of the covector expression, built once
  and kept), in covector and in dual-form versions.
- `riesz(c, inner_product)` for the Riesz representative of a covector (a
  mass solve), next to the covector and dual-form gradients that exist.
- The TRiSK energy pairings and the cross pairing as scalar leaves (in
  `TODO.md`), so the Hamiltonians of the TRiSK models are composed
  functionals.

## I. Solvers are not differentiated

Decided in review: solvers do not become differentiable and there is no
solve as a node of a graph. The graphs build the residuals and Jacobians
that the solvers consume. A model that would nest a solve inside a
tendency (an elliptic inversion, a diagnostic variable, an implicit
closure) introduces the unknown of that solve as an auxiliary variable and
writes the model as one larger coupled system: the unknown is one more
component of the multi-form and its equation one more row of the residual.
`tangent()` and `adjoint()` of that residual are the blocks of the coupled
Jacobian and of its transpose, and the existing solvers do the rest.

What a time integrator (GEMINA-DEC) does for an implicit stage
`R(x, p) = 0`, with `J = R_x` at the converged stage, using only what
exists:

```
tangent:   J xdot = -R_p pdot                    LinearSolver::solve
adjoint:   J^T lambda = xbar                     LinearSolver::solve_transpose
           pbar = -R_p^T lambda                  adjoint(R, lambda, {p})
second:    J^T lambdadot = xbardot - (R_xx[xdot] + R_xp[pdot])^T lambda
                                                 the same matrix; the right-hand side
                                                 is a tangent of the adjoint graph
```

The integrator builds one `LinearProblem` on the stage Jacobian (from
`jacobian()` of the residual graph, assembled or matrix-free) and uses it
for all three, so the preconditioner is shared, as the report observes.
The adjoint is that of the converged stage, not of the Newton iteration:
its error is of the size of the forward residual, so gradients are as
accurate as the solver tolerances. That choice and its tests belong to the
integrator's plan.

`inverse(A)` stays as it is: a linear operator that wraps a `KSP` (the
inverse of a non-diagonal star), linear in its argument with the
transposed solve as its transpose. It is not differentiable in the
coefficients of `A`; a model that needs that uses an auxiliary variable.

Nothing is added to `LinearSolver`, `NonlinearSolver`, `LinearProblem` or
`NonlinearProblem` by this plan, apart from the residual helper of G.2.
`NonlinearSolver` may use the `Piecewise` Jacobian of section J for Newton
steps where it has one; that is an option of its Jacobian mode, measured
in the benchmark of section M before it becomes a default.

## J. Exactness, and how it is reported and tested

`has_exact_jacobian()` is two-valued. Differentiation needs more, per
order and per input:

- `Exact`: the derivative of the discrete operator.
- `Piecewise`: the derivative of the active branch of an operator that is
  piecewise smooth (section F). Correct wherever the operator is
  differentiable; at a switching point it is one element of the
  generalized derivative. This is what a discrete adjoint of an upwind or
  limited scheme uses in practice.
- `Approximate`: terms dropped or frozen (Picard), used only on request.
- `None`: building the transformation throws `TypeError`.

`differentiability()` on operators (`DerivativeQuality` per order and
input) and `derivative_quality(order, leaves)` on `ComposedOperator` and
`ComposedFunctional` (the weakest node on the paths) report it.
`has_exact_jacobian()` keeps its meaning (`Exact` at order 1), so the
solvers' choice of Newton or Jacobian-free Newton–Krylov does not change.

`Linearization` gets the kind `Piecewise` for `tangent()`, `adjoint()`,
`jacobian()` and the functional gradients: exact where a node is exact,
the active branch where it has one, `TypeError` otherwise. `Exact` stays
strict, and `Approximate` keeps each node's own rule.
`BilinearOperator` gets `piecewise_jacobian_left` and
`piecewise_jacobian_right` (for the interior product:
the velocity derivative of section F and `derivative_in_form()`).

Checks, as public functions and in `tests/operator_contract.hpp`:

- `check_jacobian` (exists): Taylor remainder of the tangent, order 2.
- `check_adjoint`: `|<DG v, w> - <v, DG^T w>|` relative to the norms, to
  round-off, for random `v`, `w`, with the data parts of G.2 where the
  operator reads data.
- `check_second_derivative`: Taylor remainder of the adjoint product,
  `|DG(x + h v)^T w - DG(x)^T w - h (D^2 G(x)[v])^T w|`, order 2, and the
  symmetry `<D^2 G[v1, v2], w> = <D^2 G[v2, v1], w>` to round-off.
- Agreement of `tangent()` and `adjoint()` with the Jacobian objects
  (exists for first order), and of `adjoint` then `tangent` with `tangent`
  then `adjoint`.
- `check_nonlinear_contract` and a new `check_bilinear_contract` run them
  for every operator, the TRiSK operators and the cup products of twisted
  forms included, in dimensions 1–3, both mappings, periodic and bounded
  grids, on 1, 2 and 4 ranks. `Piecewise` operators are tested at points
  away from their switches, and with the smooth variant where there is
  one. The Taylor tests of the weight rules keep the step sizes the exact
  Jacobian tests found necessary (the kinks of the Z-type indicators).

## K. What optimization will need later

Not planned here; listed so the design above is checked against it:

- A reduced functional with value, gradient and Hessian action on one
  control vector maps onto TAO's callbacks; G.4 makes mixed controls one
  `Vec`, and H gives the inner product an optimizer should use for
  mesh-independent behaviour.
- Boundary controls and essential-data controls are leaves (G.2), with
  boundary functionals to regularize them.
- Gauss–Newton Hessians need only C.1 and C.2; exact Newton needs C.3.
- Bound constraints act on controls and need nothing from the operators.
- Full-space (all-at-once) methods need the residual derivatives of
  section I as block operators; `tangent()` and `adjoint()` of a residual
  graph are those blocks, matrix-free, and `jacobian()` assembles them.
- Regularization terms are `ComposedFunctional`s.

## L. Fit with the stencil DSL

A separate plan (pull request 99) designs a DSL that lowers
`ComposedOperator` graphs to fused loop nests. The two fit as follows:

- Differentiation happens on the `Expr` graph, before lowering. Tangent,
  adjoint and second-order graphs are ordinary graphs, so whatever lowers
  a graph lowers its derivatives, and fusion applies across a value and
  its derivative when they are evaluated together.
- The node rules are what the DSL needs per stencil node: a transposed
  (scatter) form, and derivatives of the pointwise and weight expressions.
  Until the DSL generates them, they are the hand-written scatter kernels,
  the pointwise derivative expressions and the dual-number scalar. Once it
  can differentiate a stencil expression symbolically, those are replaced
  node by node without changing the public interface of this plan.
- Nothing here adds a second evaluator: the transformed graphs run through
  `ComposedOperator::apply`, today's or the DSL's.

Agreed with that plan:

- Its intermediate representation has `tangent` and `adjoint` of stencil
  statements, composable for second order, so the transpose and partial
  nodes of a lowerable operator need no hand-written kernel once the
  operator is lowered. Adjoints of stencils are then generated in gather
  form (each output point sums the contributions it receives), without
  atomics or `ADD_VALUES`, at the price of covector ghosts and of point
  values on a halo wider by the stencil radius; the scatter kernels remain
  the fallback and the reference they are tested against. The data parts
  of covectors (G.2) are the rows of the gather form on the boundary and
  exterior cells.
- A `Linearization` rule is a stop-gradient mark in a statement. The
  frozen extrusion `E` of section F is the extrusion statement with the
  side switch and the weights behind that mark, and its exact derivative
  the same statement without it. The extrusion is lowered late in that
  plan, so the dual-number scalar is the bridge until then.
- A value with its tangent, or with its adjoint, stays expressible as one
  multi-output composed operator, which is the unit the DSL compiles and
  fuses.
- Krylov inverses, assembled stars and Python-defined operators are not
  lowered; their derivatives stay with the rules of this plan.

## M. Python, documentation, tests

- **Python:** every new method is mirrored (the second-derivative methods,
  `differentiability`, `derivative_quality`, the `Piecewise` kind, the
  convenience operators, `hessian_action`, `riesz`, the data leaves,
  `GlobalSpace`, the material operators, the checks), with NumPy-style
  docstrings.
- **Docs:** a user-guide page `differentiation.rst` (decided, P.14)
  that gathers what `products.rst` says about derivative graphs and adds
  the products and conventions, what can be differentiated against,
  boundary and essential data as inputs, exactness and the `Piecewise`
  kind, the checks, how a model writes a nested solve as a coupled system,
  and a worked inverse problem; sections in `products.rst` (the frozen
  extrusion node, exact and piecewise derivatives of each reconstruction)
  and `boundary-conditions.rst` (data parts of tangents and covectors);
  the capability contract in `AGENTS.md`, the architecture page, and
  `docs/developer/testing.rst`.
- **Tests:** section J for every operator, plus gradient checks of small
  end-to-end problems written in the test with the existing solvers: a
  steady nonlinear Poisson problem with a coefficient control and one with
  a boundary-data control, each solved as a coupled system with its
  adjoint from `solve_transpose`; one explicit and one implicit time loop,
  checked against finite differences and against each other.
- **Benchmark:** cost of tangent, adjoint and second-order products
  relative to `apply`, per operator and for a shallow-water-like tendency,
  in `benchmarks/`; Newton with `Piecewise` Jacobians against Picard for
  the piecewise-smooth schemes.

## N. Order of work

Each step is its own pull request on a new branch, run on Chris's go.
Steps 2 to 5 are independent of each other.

1. **Exactness and checks** (done). `DerivativeQuality`, `differentiability()`,
   `derivative_quality()`, the `Piecewise` kind with the active-branch
   derivatives that exist (`derivative_in_form`, `abs`, `min`, `max`);
   `check_adjoint`, `check_second_derivative`, `check_bilinear_contract`
   and the contract tests for every operator; the convenience operators of
   section D; `differentiation.rst` started.
2. **Second derivatives of the remaining nodes** (done). The second-derivative
   methods on `NonlinearOperator` and `NaryOperator`, differentiable
   Jacobian nodes, `atan2` and powers of two forms as expressions,
   composite operators inlined, the Python adapters, `hessian_action` and
   `riesz`, the caches of section D.
3. **Transport kernels.** The frozen extrusion node and the derivative of
   `frozen_apply` coefficients through it (3a, done); the complete, matrix-free
   velocity derivative (interior product, `TriskQ`, `MassFluxRatio`; 3b, done); the
   second-order dual type and second derivatives of the weights (3c, done on
   every stencil); face bounds on pencils (3d-1, done); mixing ratios on
   pencils with the carrier as an input (3d-2, done); face bounds and
   mixing ratios on block stencils (3d-3, done).
4. **Boundary data and essential data as inputs** (4a, 4b, 4c done). Data parts of tangents
   and covectors; transposes with data parts, operator by operator
   (exterior derivative, the stars, traces, wedges and extrusions, the
   TRiSK operators); the essential-data leaf and `constrained_residual`;
   the contract and its tests. Large enough to split in two if needed:
   linear operators and natural data first, then exterior values in the
   transport kernels.
5. **More inputs.** The two-argument star and mass with a material
   coefficient (5a, done); `GlobalSpace` scalars (5b, done).
6. **Wrap-up** (done). Direct kernels for the bilinear transposes the benchmark
   singles out (6a, done: none needed; colored assembly of adjoint-graph
   Jacobians instead); the benchmark (6a, done); the worked example in
   `examples/` (C++ and Python), the end-to-end gradient tests, the status
   list in `README.md`, remaining items in `TODO.md` and this file marked
   finished (6b, done).

GEMINA-DEC can start now, with what `main` has: first-order tangents and
adjoints of any graph, and second order for models whose operators are
linear, bilinear and pointwise. It needs step 1 to flag what a sensitivity
run computed, step 2 for second order through nonlinear operators, step 3
for Lie–Poisson models with upwind or WENO transport at second order and
for exact derivatives of frozen transports, step 4 for boundary and
essential data as controls, and step 5 for material and scalar parameters.

## O. What GEMINA-DEC relies on

The interface its plan is written against, so changes here are checked
against it:

- `tangent(y, {{leaf, direction}, ...}, kind)` and
  `adjoint(y, ybar, {leaves}, kind)` on `Expr`, and composed operators of
  the results with shared nodes;
- `ComposedFunctional` with `covector_expression()` and
  `gradient_expression()`;
- `frozen_apply` and the frozen extrusion node, with derivatives in the
  frozen point;
- `derivative_quality()` and the `Piecewise` kind, to refuse or flag a
  sensitivity run;
- boundary data, exterior values and essential data as leaves, and
  `constrained_residual` for implicit stages with essential conditions;
- `GlobalSpace` and the two-argument material operators for parameters;
- `check_adjoint` and `check_second_derivative` reused on whole
  tendencies;
- covectors as coefficient vectors in the layout of `MultiFormSpace`;
- `LinearProblem`, `LinearSolver::solve` and `solve_transpose` as they
  are, for the linearized and transposed stage solves it poses itself.

## P. Decisions

Chris's review of 2026-12-13, question by question (the numbers are those
of the first version of this plan).

1. **How derivatives are represented:** graph transformations, with the
   Jacobian objects kept for assembly and the solvers.
2. **Highest order:** second order for everything differentiable, third
   only where it is free (multilinear nodes and pointwise chains).
3. **Derivatives of the reconstruction weights:** the in-house dual-number
   scalar, hand-derived formulas allowed later where it measures too slow.
4. **Piecewise-smooth operators:** differentiate the active branch.
5. **Naming the inputs:** any leaf, argument or parameter; no new leaf
   kind.
6. **Scalar parameters:** `GlobalSpace(k)`.
7. **Coefficients inside operators:** the diagonal star and mass with a
   material coefficient as two-argument operators first, the other stars
   with materials later, geometry not at all.
8. **Boundary data and essential values:** differentiable inputs, in this
   plan (the recommendation was a `TODO.md` item; section G.2 is new).
9. **Covector convention:** coefficient vectors for all products, with
   converters to dual forms and Riesz representatives.
10. **Adjoint of a nonlinear solve:** not needed in DecLib++. Solvers are
    not differentiated; models introduce auxiliary variables and write a
    larger coupled system (section I). Where an integrator differentiates
    its own implicit stage it uses the converged solution, as recommended.
11. **`Functional`:** extended with `hessian_action`; `ComposedFunctional`
    added (it is on `main`).
12. **Overlap with other plans:** already done elsewhere. The exact
    Jacobians of the differentiable weight rules, with the dual-number
    scalar, landed with the extrusion reconstructions plan (pencils, then
    block, directional and sector rules); the TRiSK operators and the cup
    products of twisted forms landed with their plan and are in the
    contract tests. What they leave for this plan is in sections E, F and
    G.2.
13. **Python-defined operators:** once differentiable by default, twice
    when the subclass implements the second-derivative methods.
14. **Names:** `differentiation.rst`, `tangent()`, `adjoint()`,
    `ComposedFunctional`, `GlobalSpace`, as written. `ImplicitOperator`
    went with the solver nodes.

General notes of the review: multi-form spaces are treated in a unified
way by operators and solvers (stated at the top; the plan has no separate
multi-form interfaces); solvers need not be differentiable (section I).

Changes that follow from the decisions and were not asked for one by one:
`LinearOperator::expression()`, the unrolling of the operator algebra into
graphs, is dropped with the solver nodes (section D), and the
`Linearization::Piecewise` kind is how the active branch is asked for
(section J).
