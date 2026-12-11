# Plan: differentiable operators

This file is a plan, not documentation. It describes how DecLib++'s
operators (`LinearOperator`, `BilinearOperator`, `NonlinearOperator`,
`ComposedOperator` and its `Expr` graphs, `MultiOperator`, `Functional`) and
its solvers (`LinearProblem`, `NonlinearProblem`) become differentiable to
first and second order, in forward (tangent) and reverse (adjoint) mode, so
that a time-stepping library on top of it can compute adjoints, tangent
linear models and Hessian-vector products. The first user is GEMINA-DEC,
whose side of the work is planned in `TODO-adjoints.md` of that repository.
The method follows Zhang, Constantinescu and Smith, "PETSc TSAdjoint: a
discrete adjoint ODE solver for first-order and second-order sensitivity
analysis" (OSTI 1885149, arXiv:1912.07696), called "the report" below.

PDE-constrained optimization is a later piece of work in GEMINA-DEC. This
plan does not design it, but section K lists what it will need from here so
that nothing built now is in its way. Section P holds the open questions,
each with a recommendation. When the work is done this file is deleted and
`TODO.md` keeps what remains.

Contents

- A. What the report does, and what it asks of the spatial operators
- B. What exists now
- C. The derivative products and their conventions
- D. Derivatives of a composed operator are composed operators
- E. Rules for each kind of node
- F. Transport kernels: upwind sides and nonlinear weights
- G. What can be differentiated against
- H. Functionals
- I. Solvers
- J. Exactness, and how it is reported and tested
- K. What optimization will need later
- L. Fit with the stencil DSL
- M. Python, documentation, tests
- N. Order of work
- O. What GEMINA-DEC relies on
- P. Open questions, with recommendations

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
| parameter Jacobian `f_p` (`TSSetRHSJacobianP`) | the same products with respect to parameter leaves (G) |
| vector-Hessian-vector products `F_UU`, `F_UP`, `F_PU`, `F_PP` (`TSSetRHSHessianProduct`) | the second-order adjoint product (C.3), whose blocks they are |
| cost integrand `r` with `r_u`, `r_p`, and `psi` with its derivatives | differentiable functionals (H) |
| solves with `M - h theta f_u` and its transpose (implicit methods) | linearized solves at a solution, and their transposes (I) |

The report notes that the second-order adjoint system has the matrix of the
first-order one, so the same solver and preconditioner serve both; section I
keeps that property.

## B. What exists now

First order is largely in place, by design of the capability contract
(`AGENTS.md`):

- Every `LinearOperator` has a matrix-free `apply_transpose` and
  `pairing_adjoint`; every `NonlinearOperator` has `jacobian`,
  `apply_jacobian` and `apply_jacobian_transpose`; `BilinearOperator` gives
  `fix_left` and `fix_right`; `MultiOperator` transposes block by block.
- `ComposedOperator` forms Jacobians by the chain rule over its graph: a
  forward sweep (`apply_jacobian`), a reverse sweep that sums shared nodes
  (`apply_jacobian_transpose`, also per argument), and assembly through the
  operator algebra. `Linearization::{Exact, Approximate, Frozen}` chooses the
  rule per node; `has_exact_jacobian()` reports exactness;
  `check_jacobian()` runs a Taylor test.
- `LinearSolver::solve_transpose` solves the transposed system, with
  essential conditions and null spaces handled; `inverse(A)` uses it.
- Pointwise chains are fused into one kernel (`FusedKernel`) that also
  evaluates its first partial derivatives.
- `Functional` declares `value` and `gradient` (in the dual space, through
  the metric-free pairing). The library has no concrete functional.

What is missing:

1. **Second derivatives.** No operator gives `D^2 F`, and the graph has no
   second-order sweep.
2. **Derivatives of derivatives as graph nodes.** A Jacobian is a
   `LinearOperator` that holds its point by reference. It cannot appear
   inside another expression as a function of that point, which is what a
   model needs when its tendency contains the adjoint of a linearization
   (GEMINA-DEC's Lie–Poisson bracket adds `T_a^+ B_a`, the pairing adjoint
   of the frozen transport, applied to a gradient).
3. **Derivatives with respect to parameters.** `Expr::parameter` leaves are
   constants of the chain rule. Coefficients inside operators (the form a
   `fix_left` holds, a material of a Hodge star) are not inputs at all.
4. **Exact derivatives of the nonlinear transport.** The Jacobian of the
   extrusion with WENO or TENO weights is the Picard linearization (weights
   frozen); with the upwind reconstruction the derivative in the velocity
   is exact only with a smooth switch. A discrete adjoint built on an
   inexact Jacobian gives an inexact gradient.
5. **Differentiating through a solve.** `NonlinearSolver` has no linearized
   or transposed solve at its solution, and a solve cannot be a node of a
   graph whose inputs are differentiated.
6. **Functionals** built from expressions, with gradients and Hessian
   actions derived rather than hand-written.
7. **Checks** of adjoints (dot-product test) and of second derivatives.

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
comes from the same rules and is provided too; it is what a Taylor test of
the tangent uses.

Conventions:

- **Covectors are coefficient vectors.** `^T` is the algebraic transpose of
  the coefficient matrix, as `apply_transpose` and
  `apply_jacobian_transpose` are today: `ybar` is stored as a form of
  `range()`, `xbar` as a form of `domain()`. This is what a time integrator
  that works on whole-state vectors needs. Converting a covector to an
  element of the dual space under the pairing is a sign pattern
  (`TopologicalPairing::signs`), and to a Riesz representative is a solve
  with a mass matrix; helpers do both (H). See P.9.
- **Boundary data.** Tangent and adjoint products act on owned values, as
  every matrix of the library does: natural boundary data and exterior
  values of the point `x` are read, those of `xdot` and `ybar` are not
  (section G.4 discusses boundary data as an input).
- **Essential conditions.** Constrained values are not unknowns: tangents
  are zero there and adjoints ignore them, as `solve_transpose` does.
- **MPI and Kokkos.** Every product is matrix-free and collective. An
  adjoint kernel scatters with atomics and sums ghost contributions with
  `DMLocalToGlobal(..., ADD_VALUES, ...)`, as the contract already asks.

## D. Derivatives of a composed operator are composed operators

The central choice (P.1): differentiation is a transformation of the `Expr`
graph, not only a numeric sweep inside a Jacobian object.

```cpp
auto a = Expr::argument(V);
auto X = Expr::parameter(flux);                  // any leaf can be differentiated against
Expr y = (*d1)((*ip0)(X, a)) + (*ip1)(X, (*d0)(a));
auto G = ComposedOperator::create(y, {a});

ComposedPtr T = G->tangent({a, X});              // (a, da, dX)      -> DG[da, dX]
ComposedPtr A = G->adjoint({a, X});              // (a, ybar)        -> ((DG)^T ybar)_a, ((DG)^T ybar)_X
ComposedPtr S = G->second_order_adjoint({a, X}); // (a, da, dX, ybar, dybar) -> the product C.3; it is A->tangent(...)

// Inside a larger expression (what a bracket with an adjoint term writes):
std::vector<Expr> g = adjoint(y, ybar, {a});     // Expr of (DG)^T ybar with respect to a
Expr t = tangent(y, {{a, da}});                  // Expr of DG[da]
```

- `tangent(leaves)` returns the operator whose arguments are those of `G`
  followed by one direction per leaf, and whose outputs are the tangents of
  the outputs of `G`. `adjoint(leaves)` takes the arguments of `G` and one
  covector per output, and returns one covector per leaf. Parameters stay
  parameters (read by reference); a direction for a parameter is a new
  argument.
- The transformed graph shares the nodes of the original one. A multi-output
  operator `{G, tangent of G}` or `{G, adjoint of G}` evaluates each shared
  node once, which is what a time step that needs the value and a
  derivative uses.
- Closure: the derivative of every node is expressed with nodes (section
  E), so transformations compose. Second order is `adjoint` then `tangent`
  (or the reverse; the two must agree, and that is tested). A tendency that
  contains a gradient or an adjoint is differentiated like any other graph.
- `apply_tangent`, `apply_adjoint` and `apply_second_order_adjoint` on
  `ComposedOperator` are conveniences that build and cache the transformed
  operators.
- The transformations take a `Linearization` kind, like `jacobian()` now:
  with `Approximate`, nodes use their approximate rules, which gives for
  instance the frozen-weights (Picard) adjoint on request.
- **Existing Jacobian objects stay.** `jacobian()`, its stable slots, its
  assembly through the operator algebra and its use by `NonlinearSolver`
  do not change. The transformed graphs are matrix-free, and
  `G->tangent()` must agree with `jacobian()->apply` and `G->adjoint()`
  with its `apply_transpose` to round-off (tested for every node kind).
- **Operator algebra unrolls into graphs.** A `LinearOperator` built with
  `*`, `+`, `transpose`, `pairing_adjoint`, `inverse`, `diagonal(d)`,
  `fix_left(a)` or `fix_right(b)` gets `expression(const Expr& x)`, the
  graph of `A x` in which every form the operator holds by reference is a
  parameter leaf. `MultiOperator` does the same block by block. So the
  solution of a problem set up with the operator algebra can be
  differentiated with respect to the forms its operators hold, without
  rewriting the problem as an expression by hand.

The alternative, a second-order sweep inside `ComposedOperator` with one
more rule per node, is less code at first, but it does not give derivative
nodes inside other graphs (B.2), needs another hand-written sweep for each
further nesting, and gives the stencil DSL (section L) nothing to lower.

## E. Rules for each kind of node

For a node `y = f(x_1, ..., x_k)` the transformations need, per input `j`:
the tangent term `d_j f(x)[xdot_j]`, the adjoint term `d_j f(x)^T ybar`, and
both again as nodes that can be differentiated.

| Node | Tangent | Adjoint | Order available |
|---|---|---|---|
| argument, parameter, constant | the direction, or nothing | accumulates the covector | any |
| linear combination | same combination | coefficients | any |
| `LinearOperator` `A` | `A(xdot)` | `transpose(A)(ybar)` | any |
| exactly bilinear `B(a, b)` | `B(adot, b) + B(a, bdot)` | `B1(ybar, b)` and `B2(a, ybar)`, the partial transposes | any |
| pointwise chain (fused) | partials in the kernel | the same partials (diagonal) | 3 |
| `NonlinearOperator` `F` | `(x, xdot) -> DF(x) xdot` | `(x, ybar) -> DF(x)^T ybar` | what `F` declares |
| frozen extrusion `E` (section F) | per input | per input | 2 for differentiable rules |
| solve (section I) | linearized solve | transposed linearized solve | 2 |

**Partial transposes of a bilinear operator.** For `B : U x V -> W`, define
`B1(w, b) = (B(., b))^T w` in `U` and `B2(a, w) = (B(a, .))^T w` in `V`.
Both are bilinear, and the three operators are closed under partial
transposition: the partial transposes of `B1` are `B` and `B2`, and so on.
So an exactly bilinear operator is differentiable to any order once it
gives `transpose_left()` and `transpose_right()` as `BilinearOperator`s.
The default implementation goes through `fix_right(b)->apply_transpose`,
which for some operators assembles a matrix at every call; the contract
asks for matrix-free partial transposes wherever `apply` is matrix-free
(the cup product and its pairing adjoint, the centered extrusion, fiber
products, the covariant operators).

**Pointwise chains.** `FusedKernel` evaluates first partials now. It gets
second and third partials by nested forward mode in the same kernel, so a
chain stays one kernel in every derivative graph. `PointwiseMap` with
user functors takes optional second and third derivative functors; without
them it is once differentiable.

**Nonlinear operators.** `NonlinearOperator` gets
`apply_second_derivative(x, v1, v2, y)` (`D^2 F(x)[v1, v2]`),
`apply_second_derivative_transpose(x, v, w, z)` (`(D^2 F(x)[v])^T w`) and
`differentiability()`, which says to what order and how exactly (section
J). The defaults throw `TypeError` when a transformation that needs them is
built, naming the operator. Library operators that are compositions
(`LieDerivative`, `SkewLieDerivative`, the adjoint fiber term, the density
weighted velocity, `hodge_laplacian`-style derived operators) give their
graph through `expression()`, so their derivatives come from the nodes they
are made of and they need no second-derivative code of their own.

**Python-defined operators** (callback adapters) are once differentiable
through the methods they have now, and twice if the subclass implements
the two second-derivative methods.

## F. Transport kernels: upwind sides and nonlinear weights

The extrusion interior product is bilinear only with the centered
reconstruction. Its other variants read two more things from their inputs:
the upwind side from the vector field, and the nonlinear weights (WENO,
TENO, limiters, face bounds) from the form. Today's operators are partial
evaluations of one kernel with those two roles made explicit:

```
E(s, omega; w, beta)     the extrusion of beta by w, with the upwind side read
                         from s and the reconstruction weights from omega

i_X alpha                          = E(X, alpha; X, alpha)
linearization(X, alpha) beta       = E(X, alpha; X, beta)       (Picard)
approximate_jacobian_left(X, alpha) w = E(X, alpha; w, alpha)   (plus the switch term)
```

`E` is bilinear in `(w, beta)`, so its derivatives and transposes in those
two inputs are the partial transposes of section E. The scatter kernel of
the transposed linearization already computes the one in `beta`; the one
in `w` is an assembled matrix today and gets a kernel. In `s` it is
piecewise constant (sharp switch) or smooth (`UpwindSwitch`); in `omega` it
is as smooth as the weight rule.

- **`E` becomes the primitive node** behind `InteriorProduct`,
  `InteriorProductAdjoint`, `LieDerivative` and the operators built on them.
  A model that freezes sides and weights at one point and applies the
  result to another (GEMINA-DEC's brackets, any Picard iteration) writes
  that directly, and it stays differentiable in the frozen point.
- **No third derivative of the weights is ever needed.** A tendency uses
  `E` and its partial transposes (order 0 in `s` and `omega`); its
  Jacobian needs the first derivative of the weights, its second-order
  adjoint the second. With `LieDerivative` as the primitive instead, the
  same tendency would need one order more.
- **Weight derivatives by a dual-number scalar** (P.3). The weight rules
  (`lam(v)` of the reconstruction framework) are templated on their scalar
  type; `declib::ad::Dual<N>`, a value with `N` partials usable in Kokkos
  kernels, gives `d lam / d v` over the stencil, and a second-order type
  gives `d^2 lam / d v^2` contracted with a direction. One code path then
  serves every weight rule, and the planned step 8 of
  `TODO-extrusion-reconstructions.md` (exact Jacobians of the
  differentiable rules) is this mechanism at first order. Hand-derived
  formulas for the two or three most used rules remain possible where the
  dual type is too slow.
- **Rules that are only piecewise smooth** (sharp upwind switch, sharp
  TENO cutoff, MP, TVD, BVD, `FaceBound`, `MixingRatio` bounds, `abs`,
  `min`, `max`) give the derivative of their active branch, reported as
  `Piecewise` (section J). `FaceBound` and `MixingRatio` add frozen inputs
  of their own (the carrier, the bounds); the step settles their roles.
- Block and directional stencils on mapped geometries go through the same
  primitive; their weight rules are differentiated the same way.

## G. What can be differentiated against

1. **Arguments and parameter forms.** Any leaf of a graph, argument or
   parameter, can be named in `tangent()` and `adjoint()` (P.5). That
   covers initial states, forcing fields, prescribed velocities, coefficient
   fields that enter as forms, and through `expression()` (section D) the
   forms held by `fix_left`, `fix_right`, `diagonal` and Jacobians.
2. **Coefficients inside operators** (P.7). A Hodge star with a material is
   linear in the form and, for the diagonal star, a known function of the
   material's coefficient field. `HodgeStar` and `mass` with a material get
   a two-argument form `(c, x) -> star_c x`, bilinear for the arithmetic
   average and a pointwise function of `c` composed with a bilinear kernel
   for the other averages, so materials (permittivity, permeability,
   conductivity, diffusivity) are differentiable inputs. The non-diagonal
   stars with materials follow later; `TODO.md` records them.
3. **Scalar parameters** (P.6). A physical constant that scales a term is a
   `Scalar` baked into a combination node today. `GlobalSpace(k)`, a space
   of `k` real numbers stored on rank 0 that behaves as a `FormSpace` in
   `MultiFormSpace`, `Expr` and the vector layout, makes scalars leaves
   like any other: `c * x` with `c` a leaf of a `GlobalSpace` is a bilinear
   node, its adjoint in `c` a global dot product. A set of controls that
   mixes fields and numbers is then one `MultiForm`, so one PETSc vector.
4. **Boundary data and essential values** are not inputs in this plan
   (P.8). The tangent with respect to natural boundary data is nearly free
   (apply the operators to a direction that carries the data), but the
   adjoint needs transposes that return values on the extended boundary
   cells, which no operator has. `TODO.md` gets the item.
5. **Geometry** (shape derivatives, mesh coordinates) is out of scope.

## H. Functionals

- `Functional` gets `hessian_action(x, v, out)`, the derivative of the
  gradient along `v`.
- **`ComposedFunctional`**: a scalar built from expressions. New scalar
  nodes: `pair(a, b)` (`TopologicalPairing` of two expressions),
  `inner(a, b)` (`InnerProduct`, with its Hodge star), `integral(a)` (the
  sum of an n-form, or of a 0-form against the cell measures), and their
  boundary versions; sums and scalar multiples of those. Its gradient is
  the `adjoint` transformation seeded with 1, its Hessian action the
  tangent of that, so a Hamiltonian written once as an expression gives
  its variational derivative and second variation without hand-written
  code, and `gradient_expression()` puts the gradient inside a tendency
  graph.
- **Conventions.** `Functional::gradient` stays in the dual space under the
  pairing, as now. `ComposedFunctional` also gives the coefficient
  covector (the same numbers up to the pairing's signs) and, given an
  `InnerProduct`, the Riesz representative. `to_dual()` and `riesz()`
  convert any covector.

## I. Solvers

For a problem `R(x, p) = 0` with solution `x(p)`, the implicit function
theorem gives every derivative from the residual's derivatives and linear
solves with `J = R_x` at the solution:

```
tangent:   J xdot = -R_p pdot
adjoint:   J^T lambda = xbar,   pbar = -R_p^T lambda
second:    J^T lambdadot = xbardot - (R_xx[xdot] + R_xp[pdot])^T lambda,   and likewise for pbardot
```

All three use the same matrix, as the report observes for its second-order
adjoint, so one `KSP` and one preconditioner serve them.

- **`LinearSolver`** has `solve` and `solve_transpose`; nothing is missing
  for a fixed operator. For an operator that depends on differentiated
  leaves, the residual graph comes from `expression()`.
- **`NonlinearSolver`** gets `solve_linearized(b, x)` and
  `solve_linearized_transpose(b, x)`: solves with the Jacobian, and its
  transpose, at the last converged solution, with the essential conditions
  and null spaces of the problem. They need the exact Jacobian's action
  and transpose (the matrix-free shell of the transformed graph when the
  solver ran Jacobian-free), preconditioned with the matrices the solver
  already has; where a preconditioner has no transpose application they
  assemble the transposed matrix, as `LinearSolver` does on PETSc 3.22.
- **`ImplicitOperator`**: a solve as a node. `ImplicitOperator::create(R,
  unknowns, options)` is the map from the remaining leaves of the residual
  graph `R` to the solution, a `NonlinearOperator` (or `MultiOperator`-like
  map) whose tangent, adjoint and second-order products are the formulas
  above. `LinearProblem` and `NonlinearProblem` give theirs through
  `solution_operator()`. A diagnostic solve inside a tendency (an elliptic
  inversion, an implicit Hodge star) is then differentiable.
- **The adjoint is that of the converged solution, not of the Newton
  iteration** (P.10): its error is of the size of the forward residual, so
  gradients are as accurate as the solver tolerances. The documentation
  says so and the tests tighten tolerances accordingly.
- **Problem coefficients.** `sigma`, `tau` and the shift operator of
  `NonlinearProblem` are data of the solve, not differentiated inputs; a
  time integrator differentiates its own use of them.

## J. Exactness, and how it is reported and tested

`has_exact_jacobian()` is two-valued. Differentiation needs three values
per order:

- `Exact`: the derivative of the discrete operator.
- `Piecewise`: the derivative of the active branch of an operator that is
  piecewise smooth (section F). Correct wherever the operator is
  differentiable; at a switching point it is one element of the generalized
  derivative. This is what a discrete adjoint of an upwind or limited
  scheme uses in practice.
- `Approximate`: terms dropped or frozen (Picard), used only on request.
- `None`: building the transformation throws `TypeError`.

`differentiability()` on operators and `derivative_quality(order, leaves)`
on `ComposedOperator` (the weakest node on the paths) report it.
`has_exact_jacobian()` keeps its meaning (`Exact` at order 1), so the
solvers' choice of Newton or Jacobian-free Newton–Krylov does not change.

Checks, as public functions and in `tests/operator_contract.hpp`:

- `check_jacobian` (exists): Taylor remainder of the tangent, order 2.
- `check_adjoint`: `|<DG v, w> - <v, DG^T w>|` relative to the norms, to
  round-off, for random `v`, `w`.
- `check_second_derivative`: Taylor remainder of the adjoint product,
  `|DG(x + h v)^T w - DG(x)^T w - h (D^2 G(x)[v])^T w|`, order 2, and the
  symmetry `<D^2 G[v1, v2], w> = <D^2 G[v2, v1], w>` to round-off.
- Agreement of `tangent()` and `adjoint()` with the existing Jacobian
  objects, and of `adjoint` then `tangent` with `tangent` then `adjoint`.
- `check_nonlinear_contract` and a new `check_bilinear_contract` run them
  for every operator, in dimensions 1–3, both mappings, periodic and
  bounded grids, on 1, 2 and 4 ranks; `Piecewise` operators are tested at
  points away from their switches, and with the smooth switch where there
  is one.

## K. What optimization will need later

Not planned here; listed so the design above is checked against it:

- A reduced functional with value, gradient and Hessian action on one
  control vector maps onto TAO's callbacks; G.3 makes mixed controls one
  `Vec`, and H gives the inner product an optimizer should use for
  mesh-independent behaviour.
- Gauss–Newton Hessians need only C.1 and C.2; exact Newton needs C.3.
- Bound constraints act on controls and need nothing from the operators.
- Full-space (all-at-once) methods need the same residual derivatives as
  section I, as block operators; `tangent()` and `adjoint()` of a residual
  graph are those blocks, matrix-free, and `jacobian()` assembles them.
- Regularization terms are `ComposedFunctional`s.

## L. Fit with the stencil DSL

A separate plan designs a DSL that lowers `ComposedOperator` graphs to
fused loop nests. The two fit as follows:

- Differentiation happens on the `Expr` graph, before lowering. Tangent,
  adjoint and second-order operators are ordinary graphs, so whatever
  lowers a graph lowers its derivatives, and fusion applies across a value
  and its derivative when they are evaluated together.
- The node rules of section E are what the DSL needs per stencil node: a
  transposed (scatter) form, and derivatives of the pointwise and weight
  expressions. Until the DSL generates them, they are the hand-written
  scatter kernels, the in-kernel partials of `FusedKernel` and the
  dual-number scalar. Once it can differentiate a stencil expression
  symbolically, those are replaced node by node without changing the
  public interface of this plan.
- Nothing here adds a second evaluator: the transformed graphs run through
  `ComposedOperator::apply`, today's or the DSL's.

Agreed with that plan (`TODO-stencil-dsl.md`, in its own pull request):

- Its intermediate representation has `tangent` and `adjoint` of stencil
  statements, composable for second order, so the transpose and partial
  nodes of a lowerable operator need no hand-written kernel once the
  operator is lowered. Adjoints of stencils are then generated in gather
  form (each output point sums the contributions it receives), without
  atomics or `ADD_VALUES`, at the price of covector ghosts and of point
  values on a halo wider by the stencil radius; the scatter kernels of
  section C remain the fallback and the reference they are tested against.
- A `Linearization` rule is a stop-gradient mark in a statement. The frozen
  extrusion `E` of section F is the extrusion statement with the side
  switch and the weights behind that mark, and its exact derivative the
  same statement without it. The extrusion is lowered late in that plan,
  so the dual-number scalar is the bridge until then.
- A value with its tangent, or with its adjoint, stays expressible as one
  multi-output composed operator (section D), which is the unit the DSL
  compiles and fuses.
- Krylov inverses, assembled stars and Python-defined operators are not
  lowered; their derivatives stay with the rules of section E.

## M. Python, documentation, tests

- **Python:** every new method is mirrored (`tangent`, `adjoint`,
  `apply_tangent`, `apply_adjoint`, `apply_second_order_adjoint`,
  `expression`, `ComposedFunctional`, `ImplicitOperator`, the solver
  methods, the checks), with NumPy-style docstrings.
- **Docs:** a new user-guide page `differentiation.rst` (products and
  conventions, the transformations, what can be differentiated against,
  exactness, the checks, a worked inverse problem), sections in
  `solvers.rst` (linearized and transposed solves, `ImplicitOperator`) and
  `products.rst` (the frozen extrusion primitive, exact and piecewise
  derivatives of each reconstruction), the capability contract in
  `AGENTS.md`, the architecture page, and `docs/developer/testing.rst`.
- **Tests:** section J for every operator, plus gradient checks of small
  end-to-end problems (a steady nonlinear Poisson problem with a
  coefficient control; one explicit and one implicit time loop written in
  the test, checked against finite differences and against each other).
- **Benchmark:** cost of tangent, adjoint and second-order products
  relative to `apply`, per operator and for a shallow-water-like tendency,
  in `benchmarks/`.

## N. Order of work

Each step is its own pull request on a new branch, run on Chris's go.

1. **Contract and checks.** The products and conventions of section C;
   `differentiability()`; partial transposes of the exactly bilinear
   operators with matrix-free kernels; second-derivative methods on
   `NonlinearOperator` and on the pointwise maps; `check_adjoint`,
   `check_second_derivative`, the contract tests; the documentation page
   started.
2. **Graph transformations.** `tangent()` and `adjoint()` on `Expr` and
   `ComposedOperator` with respect to any leaf, multi-output sharing,
   `expression()` on the operator algebra and `MultiOperator`, partials of
   fused chains to order 3, the conveniences, agreement and closure tests.
3. **Functionals.** Scalar nodes, `ComposedFunctional`, gradients and
   Hessian actions, `to_dual()` and `riesz()`.
4. **Transport kernels.** The frozen extrusion primitive behind
   `InteriorProduct`, `LieDerivative` and the operators built on them; the
   dual-number scalar; exact first and second derivatives of the
   differentiable weight rules and of the smooth switch, active-branch
   derivatives of the others. First order here is step 8 of
   `TODO-extrusion-reconstructions.md`; the two plans share it (P.12).
5. **Solvers.** `solve_linearized`, `solve_linearized_transpose`,
   `ImplicitOperator`, `solution_operator()`, second order through solves.
6. **More inputs.** The two-argument star and mass with a material
   coefficient; `GlobalSpace` scalars.
7. **Wrap-up.** The worked example in `examples/` (C++ and Python), the
   benchmark, the status list in `README.md`, remaining items in `TODO.md`,
   and this file deleted.

GEMINA-DEC can start once steps 1 and 2 are in (models whose operators are
linear or bilinear); it needs step 3 for Hamiltonians as expressions, step
4 for Lie–Poisson models with upwind or WENO transport, and step 6 for
material and scalar parameters. Steps 3 to 6 are independent of each other.

## O. What GEMINA-DEC relies on

The interface its plan is written against, so changes here are checked
against it:

- `tangent(y, {{leaf, direction}, ...})` and `adjoint(y, ybar, {leaves})`
  on `Expr`, and the transformed `ComposedOperator`s with shared nodes;
- `ComposedFunctional` with `gradient_expression()`;
- the frozen extrusion node `E` and its partial transposes as nodes;
- `derivative_quality()` to refuse or flag a sensitivity run;
- `GlobalSpace` and the two-argument material operators for parameters;
- `check_adjoint` and `check_second_derivative` reused on whole tendencies;
- covectors as coefficient vectors in the layout of `MultiFormSpace`.

## P. Open questions, with recommendations

1. **How derivatives are represented.** Graph transformations that return
   composed operators (section D), or only numeric sweeps inside
   `ComposedOperator` with a second-order rule per node?
   *Recommended: graph transformations, with today's Jacobian objects kept
   for assembly and the solvers. They give derivative nodes inside other
   graphs, compose to any order, and are what the stencil DSL can lower.*
2. **Highest order.** Second order for everything differentiable, third
   order only where it is free (multilinear nodes and pointwise chains)?
   Third derivatives arise when a tendency contains the gradient of a
   functional and a Hessian-vector product is asked of it; with section
   F's primitive they are never needed of the reconstruction weights.
   *Recommended: yes, as stated.*
3. **Derivatives of the reconstruction weights.** A dual-number scalar type
   in the kernels, or hand-derived formulas per weight rule? An in-house
   `declib::ad::Dual` or Sacado (Trilinos)?
   *Recommended: the in-house dual type (a few hundred lines, no new
   dependency, works in Kokkos kernels), with hand-derived formulas allowed
   later for rules where it measures too slow.*
4. **Piecewise-smooth operators.** Differentiate the active branch and
   report `Piecewise`, or refuse them (`None`) unless a smooth variant is
   selected?
   *Recommended: active branch, reported, with the smooth variants
   (`UpwindSwitch`, `TenoCutoff::Smooth`) documented as the way to get
   `Exact`.*
5. **Naming the inputs.** Any leaf (argument or parameter) can be
   differentiated against by passing its `Expr` handle, or a new leaf kind
   (`Expr::control`) marks the differentiable parameters?
   *Recommended: any leaf. No new kind, no change to how solvers see
   arguments, and nothing to decide when the graph is built.*
6. **Scalar parameters.** `GlobalSpace(k)` so numbers are leaves and mixed
   controls are one vector (step 6), or represent constants as uniform
   fields, or leave scalars out for now?
   *Recommended: `GlobalSpace` in step 6. Uniform fields cannot scale a
   form of intermediate degree, and optimization will want one control
   vector.*
7. **Coefficients inside operators.** Which first: the diagonal star and
   mass with a material coefficient as two-argument operators (step 6), the
   Galerkin and other stars with materials later, geometry not at all?
   *Recommended: as stated. Material inversion for Maxwell and diffusion
   is the most direct first use.*
8. **Boundary data and essential values as inputs.** In this plan, or a
   `TODO.md` item until boundary control is needed?
   *Recommended: a `TODO.md` item. The adjoint needs transposes onto the
   extended boundary cells for every operator, a contract extension of its
   own size.*
9. **Covector convention.** Coefficient vectors with algebraic transposes
   everywhere (as `apply_jacobian_transpose` now), with converters to dual
   forms and Riesz representatives, or dual-space forms everywhere (as
   `Functional::gradient` now)?
   *Recommended: coefficient vectors for all products, converters for the
   rest, `Functional::gradient` unchanged. Time integrators and PETSc
   solvers work on coefficient vectors; the converters cost a sign pattern
   or one mass solve at the end of a run.*
10. **Adjoint of a nonlinear solve.** By the implicit function theorem at
    the converged solution, or by differentiating the Newton iteration?
    *Recommended: implicit function theorem. One transposed linear solve
    per adjoint, independent of the iteration count, exact up to the
    forward tolerance.*
11. **`Functional`.** Extend it with `hessian_action` and add
    `ComposedFunctional` (section H), or leave functionals to user
    libraries?
    *Recommended: extend and add. GEMINA-DEC's Hamiltonians, entropies and
    cost terms are all scalars of expressions.*
12. **Overlap with the reconstruction plan.** Do step 8 of
    `TODO-extrusion-reconstructions.md` (exact Jacobians of the
    differentiable rules) as step 4 here, with the dual-number scalar, or
    there first with hand-derived formulas?
    *Recommended: here, once, with the dual type; that plan's step 8 then
    reduces to its implicit benchmarks. Operators of
    `TODO-trisk-cup-products.md` join the contract of section J as they
    land.*
13. **Python-defined operators.** Once differentiable by default, twice
    when the subclass implements the second-derivative methods?
    *Recommended: yes.*
14. **Name of the page and of the transformations.** `differentiation.rst`;
    `tangent()`, `adjoint()`, `apply_second_order_adjoint()`;
    `ImplicitOperator`; `ComposedFunctional`; `GlobalSpace`.
    *Recommended: as written.*
