# Plan: learned forms and expressions

This file is a plan, not documentation. It describes how DecLib++ gets
learned (data-driven) components: quantities given by a parameterized
model, a neural network evaluated through libtorch or a simpler parametric
family, that enter the library as forms and as nodes of `Expr` graphs. The
first use is a learned material inside a Hodge star. The same object
serves the two other uses that downstream models ask for, learned energy
densities (data-driven Hamiltonians) and learned form-valued terms
(forcings, closures), so the plan designs one mechanism and lists the three
uses as its instances.

It builds on two plans that are open for review:

- `TODO-differentiable-operators.md` (pull request 98, "the differentiation
  plan"): derivatives of a composed operator as composed operators, with
  respect to any leaf; `GlobalSpace` scalars; `ComposedFunctional`; the
  two-argument material star; linearized and transposed solves.
- `TODO-stencil-dsl.md` (pull request 99, "the kernel plan"): lowering of
  graphs to fused generated kernels, with statement-level tangents and
  adjoints.

Both have open questions. This plan assumes their recommendations are
accepted where it depends on them (the differentiation plan's P.1, P.5,
P.6, P.7 and P.11; the kernel plan's N.1, N.9 and N.23); section N names
what changes if they are not.

Training is not planned here. The loss, the data, the optimizer and the
adjoint of a time integration belong to the codes built on the library
(GEMINA-DEC, AdvectionModelDEC, HodgeLaplacianDEC). DecLib++ provides what
they cannot write themselves: the parameterizations, their derivatives
with respect to the parameters and the inputs, the stars that take a
learned coefficient with their guarantees, and the libtorch integration.
GEMINA-DEC's side (data-driven Hamiltonians, forcings and materials as
model components) is planned in `plans/TODO-data-driven-components.md` of
that repository.

Section N holds the open questions, each with a recommendation. When the
work is done this file stays in `plans/`, marked finished at the top, and
`TODO.md` keeps what remains.

Contents

- A. The idea: one learned map, three uses
- B. What exists now
- C. The learned map
- D. Where its output goes: coefficients, energies, sources
- E. Structure by construction
- F. Derivatives
- G. The libtorch integration
- H. Fit with the kernel plan
- I. Interfaces
- J. Tests
- K. Documentation
- L. What downstream codes rely on, and what stays with them
- M. Order of work
- N. Open questions, with recommendations

---

## A. The idea: one learned map, three uses

A **learned map** is a function with trainable parameters `theta` that
acts point by point on collocated fields:

```
y_i = N(theta; f_i)        at every site i
```

`f_i` are the input values at the site (the features: `F` numbers), `y_i`
the output values there (`C` numbers), and the same `theta` (`P` numbers)
serves every site. It is the pointwise map the library already has
(`PointwiseMap`, the fused pointwise chains), with a parameter input and a
backend that can be a neural network.

| Use | Inputs | Output | Where the output goes |
|---|---|---|---|
| Static material | coordinates, given fields | a coefficient: 1, `n` or `n(n+1)/2` components | the coefficient argument of a Hodge star |
| State-dependent material | point values and invariants of the state | the same | the same; the star becomes nonlinear in the state |
| Energy density | point values of the state | one scalar `e` | `integral(e)`, a functional; its gradient is the map `f -> de/df` |
| Source | point values of the state, time | tendencies of some variables | a form added to a tendency, or a flux under `d` |
| Dissipation coefficient | point values of the state | a positive or positive semi-definite coefficient | a star inside a symmetric (metric) operator |

Three properties make this the right cut:

- **The learned part enters through the metric, the energy and the
  sources only.** The exterior derivative, the pairings and the cup
  products carry no parameters, so `d d = 0`, the discrete Stokes theorem
  and the conservation laws that follow from them hold to round-off for
  every `theta`, also a poorly trained one. This is the approach of Trask,
  Huang and Hu, "Enforcing exact physics in scientific machine learning: a
  data-driven exterior calculus on graphs" (arXiv:2012.11799), which learns
  the Hodge stars and keeps the topology exact, here with DecLib++'s stars
  in place of learned diagonal ones (their case is the `FieldModel` of
  C.6).
- **Everything else is the graph that exists or is planned.** A learned
  map is a node of an `Expr` graph. Its output is a form, its parameters
  are a leaf, and the differentiation plan's transformations give tangents
  and adjoints of any graph that contains it once the node has its rules
  (section F).
- **Guarantees come from the parameterization** (section E): the output
  passes through a head that makes it positive, symmetric positive
  definite, convex, or conservative by construction, so no check can fail
  in the middle of a run or of a training.

## B. What exists now

- **Materials.** `Material` holds a positive scalar, a diagonal tensor or
  a full symmetric positive definite tensor, given by a host function of
  the coordinates (`from_function`), per primal `n`-cell (`from_cells`) or
  by the values of a 0-form (`from_form`: piecewise constant per cell when
  the form is hosted on the dual complex, multilinear from vertex values
  when hosted on the primal one). It is immutable.
- **Stars that read it.** Every scheme takes a material where it is
  defined: `Diagonal` (diamond averages per primal-dual pair, four
  averages), `Galerkin` at orders 2, 4 and 6 (inside the mass matrix, at
  the quadrature points), `DiscreteGeometric` (per region of a cell),
  `MetricAveraged` and `Collocation` (inside `kappa`, at the points of the
  stencil). `HighOrder` takes none at orders 4 and 6, and
  `BoundaryHodgeStar` takes none. The sparse direction of a pair is
  assembled once when the star is created, from the material sampled on
  the host; the other direction is a Krylov solve with the star of
  `Material::reciprocal()`.
- **Pointwise algebra** on 0-forms and `n`-forms (the latter as densities,
  `|sigma| f(x / |sigma|)`), fused into one kernel with first partial
  derivatives, and `PointwiseMap` with user functors.
- **Point values of any form.** `ProxyReconstruction` gives the components
  or the vector proxy of a `k`-cochain at cell centres or vertices as a
  0-form, second order, with its transpose.
- **`Functional`** declares `value` and `gradient`; the library has no
  concrete one.
- **Planned by the differentiation plan:** differentiation against any
  leaf; `GlobalSpace(k)`, a space of `k` real numbers that behaves as a
  form space; `ComposedFunctional` with `integral`, `pair` and `inner`
  nodes; the two-argument star `(c, x) -> star_c x` for the diagonal scheme
  (its step 6; "the non-diagonal stars with materials follow later");
  `DerivativeQuality`; the solve as a node.
- **Planned by the kernel plan:** lowering of d, the diagonal star and
  pointwise nodes to fused kernels; assembled stars and solves stay opaque.

What is missing:

1. A map with trainable parameters, and any use of libtorch.
2. A material that is an input of a graph. Stars are assembled once from
   an immutable material, so a coefficient that changes (with `theta`
   between optimizer iterations, or with the state during a run) has no
   path into a star.
3. The derivative of a non-diagonal star with respect to its material.
4. A guarantee that a computed coefficient is admissible.
   `Material::matrix()` throws when a value is not symmetric positive
   definite, which is a check at evaluation time.
5. A way back from point values to cochains of intermediate degree
   (the reverse of `ProxyReconstruction`), which a learned flux needs.

## C. The learned map

### C.1 Sites

A learned map acts at **sites**, the points of one storage stratum:

- `Sites::Cells`: the centres of the primal `n`-cells, where dual 0-forms
  and primal `n`-forms are stored;
- `Sites::Vertices`: the primal vertices, where primal 0-forms and dual
  `n`-forms are stored.

These are the spaces the pointwise algebra accepts today. An `n`-form
enters as its density (value over cell measure) and an `n`-form output
leaves multiplied by the measure, as in `PointwiseMap`. A third kind of
site, the sample points of a particular star, is section D.4.

### C.2 Inputs

Any `Expr` whose space lives at the sites is an input; a form valued in a
bundle of rank `r` contributes `r` columns. Besides forms of the state and
parameter forms, three kinds of input are provided as leaves:

- the coordinates of the sites (rank `n`; on periodic axes the user builds
  periodic encodings with the pointwise `sin` and `cos` nodes);
- the time, a leaf of `GlobalSpace(1)` broadcast to the sites;
- the local cell size, for laws meant to depend on the resolution.

Forms of other degrees reach the sites through nodes the user writes:
`ProxyReconstruction` for the proxy of a `k`-form, stars, products, and a
small set of **invariant helpers** added by this plan (`|u|^2`, `u . v`,
the invariants of a symmetric tensor) so that a law meant to be
frame-indifferent is given invariants and not components (N.19).

The model carries an affine normalization of its inputs and outputs
(offsets and scales, fixed, saved with the model, not trained), so that
physical units do not decide the conditioning of the training.

### C.3 Output and head

The raw output of the model passes through a **head** (section E) and
becomes a form at the sites: a 0-form or an `n`-form of a chosen space,
valued in a trivial bundle of rank `C`. The head is part of the node, so
the derivative of the node is that of head and model together.

### C.4 Parameters

`theta` is one leaf, a form of `GlobalSpace(P)` (the differentiation
plan's G.3), so one PETSc vector:

- an optimizer of a downstream code sees one control vector, and controls
  that mix `theta` with fields and scalars are one `MultiForm`;
- the vector is the single source of truth. The model copies it into its
  own storage when `Form::state()` of the leaf changes, and every rank
  holds the same copy;
- the covector `thetabar` of an adjoint product is the sum over ranks of
  the per-rank contributions, one `MPI_Allreduce` of `P` numbers.

**Layout.** `theta` is the concatenation of the model's parameter
tensors, and the model description lists them: for each tensor its name,
its shape and its offset in `theta`, in order, contiguous, without gaps,
each stored row-major. The layout is fixed for the life of a model, is
saved with it (G.7), and holds for `thetabar` and for every direction in
`theta` as well. A downstream optimizer that preconditions by tensor
shape (Shampoo, SOAP) or sets options per tensor (weight decay on
weights and not on biases) wraps each block as a shaped view of the
vector without copying it. `Model::parameter_layout()` returns the list
(section I). GEMINA-DEC's plan asks for this (N.23).

A model whose parameters are one value per site (C.6, `FieldModel`) keeps
them in an ordinary form space instead. Its layout has one entry that
says so; it is distributed and has no tensor view.

### C.5 The node

```cpp
Expr theta = Expr::parameter(theta_form, "theta");            // GlobalSpace(P)
Expr y     = learn::learned(model, theta, {f1, f2}, range);   // forms at the sites -> a form of `range`
```

`learned` is a node with `m + 1` inputs. It has no coupling between sites:
its derivative in the inputs is block diagonal, a `C x F` matrix per site.
Its rules for the differentiation plan (one more row of that plan's table
in section E):

| Product | Formula |
|---|---|
| value | `y = N(theta; f)` |
| tangent | `ydot = N_f fdot + N_theta thetadot` |
| adjoint | `fbar = N_f^T ybar`, `thetabar = sum_i N_theta^T ybar_i` |
| second-order adjoint | the tangent of the adjoint, in `(f, theta)` jointly |
| order available | what the model declares: 3 for smooth activations |

The node evaluates the owned sites of each rank in batches; ghost values
of its output come from the ordinary halo exchange of the output form.

**The local Jacobian.** A model called inside a Krylov iteration would
cost a network evaluation per iteration. Instead the node can store
`N_f` at a linearization point, `C x F` numbers per site, computed with
`min(C, F)` derivative passes, as a cell field. The Jacobian action, its
transpose and its assembly (a block-diagonal matrix) are then ordinary
Kokkos kernels, and they are what the solvers and the kernel plan see.
Derivatives in `theta` are never stored (`P` is large): they are products
only (N.11).

**Static maps.** A learned node all of whose inputs are parameters (not
arguments, not the time) is *static*: its value changes only when a leaf
changes. A composed operator evaluates it once per state of its leaves
and reuses the output, and the differentiation transformations accept its
output as a place to stop: `adjoint(y, ybar, {c})` with `c` a static
interior node returns the covector accumulated at `c`. Section F.4 uses
this to keep the network out of a time loop.

### C.6 Models

`learn::Model` is the backend-neutral interface (section I). Four
implementations:

- **`TorchModel`**: a libtorch module (section G). Networks.
- **`AnalyticModel`**: a C++ functor templated on its scalar type,
  differentiated with the dual-number scalar of the differentiation plan
  (`declib::ad::Dual`). Runs inside Kokkos kernels, needs no libtorch.
  For classical parametric laws with trainable constants (a power law, a
  polynomial equation of state, a relaxation rate), for small fixed
  networks, and for testing every rule in builds without libtorch.
- **`FieldModel`**: no function at all, `theta` is one raw value per site
  and component and the head maps it to the output. This is a coefficient
  field as the unknown (material inversion without a network, and the
  learned diagonal star entries of the data-driven exterior calculus
  paper). Its parameters live in a form space.
- **`PythonModel`**: a Python `torch.nn.Module` called from the Python
  interface (G.6).

### C.7 Maps that are not pointwise

A model that reads a neighbourhood (a convolution, a stencil patch) is a
pointwise map of gathered inputs: linear shift nodes collect the
neighbours of a site as extra columns. The plan does not add
convolutional or graph layers as first-class objects (N.16).

## D. Where its output goes: coefficients, energies, sources

### D.1 Coefficients of Hodge stars

**The two-argument star.** Every scheme that takes a `Material` gets the
form the differentiation plan gives the diagonal star:

```cpp
auto S  = MaterialHodgeStar::create(V1, hodge_options, material_options);   // (c, x) -> star_c x
Expr K  = learn::learned(model, theta, {coordinates(C0)}, C0_tensor);       // coefficient form at the cells
Expr D  = (*S)(K, E);
```

`c` is a **coefficient form**: a 0-form at `Sites::Cells` (read as
piecewise constant on the primal `n`-cells) or at `Sites::Vertices` (read
multilinearly), of rank 1, `n` or `n(n+1)/2`. These are the two readings
of `Material::from_form`, so `S->fix_left(c)` equals
`HodgeStar::create(V1, options, Material::from_form(geometry, c))` to
round-off, which the tests assert, and `HodgeStar` with an immutable
`Material` stays as it is. The material options (average, series,
reading) keep their meaning.

**The sparse direction is linear in the coefficient.** For every
non-diagonal scheme the matrix of the sparse direction is

```
M(c) = sum over sites s and components ab of   c_s^ab  M_s^ab ,     M_s^ab symmetric and local,
```

where `M_s^ab` are the element matrices of the cells (Galerkin, discrete
geometric) or the contributions of the stencil points that read site `s`
(metric-averaged, collocation). So with `y = sigma M(c) x` (`sigma` the
row signs of the star):

- tangent in `c`: `ydot = sigma M(cdot) x`, the same kernel with `cdot` in
  place of `c`;
- adjoint in `c`: `cbar_s^ab = (sigma ybar)^T M_s^ab x`. For the Galerkin
  star this is the quadrature over the cell of the product of the two
  reconstructed proxies, `sum_q w_q [W sigma ybar]_a(x_q) [W x]_b(x_q)`,
  symmetrized: both cochains are reconstructed at the quadrature points of
  the cell and contracted there. No matrix is involved;
- second order: `(c, x) -> y` is bilinear, so its second derivatives are
  the mixed terms and its partial transposes are closed under
  transposition, as for every bilinear operator of the differentiation
  plan.

The diagonal star is the composition of the diamond average `wbar = A(c)`
(linear for `Arithmetic` and `Point`, rational and smooth for `Harmonic`
and `Layered`) with a pointwise product, so `cbar = A'(c)^T (ybar .
sigma . ratio . x)`. Both pieces are kernels today.

**The inverse direction** applies `M(r)^{-1}` with `r = c^{-1}` the
reciprocal coefficient (pointwise, a small matrix inverse per site for
tensors, `rdot = -r cdot r`). Its derivative is the solve rule of the
differentiation plan: `ydot = -M(r)^{-1} M(rdot) y`, and
`rbar_s^ab = -lambda^T M_s^ab y` with `M(r) lambda = ybar`, one more solve
with the same symmetric positive definite matrix, the same `KSP` and
preconditioner. `star_c^{-1} = star_{1/c}` stays exact, as now. The cross
pairing of the cross-paired stars is metric-free, so the coefficient
passes through it unchanged.

**Refresh.** An assembled star whose coefficient is a leaf refills its
values (the sparsity pattern does not depend on `c`) when `c.state()`
changes, through the mechanism `fix_left` uses for frozen forms
(`cache_key`). The preconditioner of the inverse direction is rebuilt
with it, or kept for a number of refreshes on request.

**Two regimes**, with different costs:

- *Static* (`c` depends on `theta` and fixed fields). The coefficient
  changes once per optimizer iteration. A forward run costs what it costs
  today: the stars are assembled once. In an adjoint run the covector
  accumulates at `c` (one form, summed over all steps and stages), and
  the network is differentiated once at the end,
  `thetabar = N_theta^T cbar` (F.4).
- *State-dependent* (`c` depends on the state). The model is evaluated at
  every evaluation of the operator and the star is a nonlinear operator.
  Its Picard linearization freezes `c` (`Linearization::Frozen` on that
  input), which is symmetric positive definite and is the natural
  preconditioner; the exact Jacobian adds
  `sigma M(N_f fdot) x`, formed with the local Jacobian of C.5. An
  assembled star must refill at every evaluation, which is correct and
  slow; the matrix-free application `(c, x) -> y` is step 8 (N.7). The
  diagonal star is a kernel from the start.

**Derived operators.** `codifferential`, `hodge_laplacian` and `mass` with
a `MaterialSet` get overloads that take coefficient expressions, built
from the two-argument stars.

### D.2 Energy densities (data-driven Hamiltonians)

With the differentiation plan's `ComposedFunctional`, a learned energy is

```cpp
Expr e = learn::learned(model, theta, {rho, s}, Vn);     // n-form: |cell| e(rho_i / |cell|, s_i / |cell|)
auto H = ComposedFunctional::create(integral(e) + known_terms, {rho, s});
```

- Its gradient is the adjoint transformation seeded with 1: the map
  `f -> de/df`, one reverse pass of the model per batch, returned as
  0-forms at the sites (the dual space of the `n`-forms under the
  pairing, as `Functional::gradient` has it).
- A model's tendency applies its bracket to this gradient. Differentiating
  the tendency therefore needs the second derivatives of `e`, and a
  Hessian-vector product of a cost needs the third. The node gives them
  because **the derivative of a learned map is a learned map**:
  `model->input_gradient()` is the model `f -> de/df` with the same
  `theta`, and it has tangent, adjoint and second-order products of its
  own, computed by differentiating the same module once more. The orders
  are: forward run 1, first-order sensitivities and Newton solves 2,
  exact Hessian-vector products 3.
- Energy maps therefore need smooth activations. A model with a
  piecewise-linear activation has a second derivative that is zero almost
  everywhere, and building an energy from it throws `TypeError`.
- The local Hessian `e_ff`, a symmetric `F x F` matrix per site, is the
  local Jacobian of the gradient map; implicit integrators use it as in
  C.5.
- "Known plus learned" is graph addition: `integral(e_known) +
  integral(e_theta)`. A correction that vanishes at a reference state with
  its first derivatives is a head (E.2).

A quadratic energy of a linear medium with a learned coefficient,
`1/2 <x, star_c x>`, is D.1 inside `pair`. D.1 and D.2 are the two ways
to learn a constitutive relation: a coefficient for linear media, a
potential for nonlinear ones. In a Hamiltonian model a state-dependent
coefficient inside a quadratic energy is not the gradient of that energy,
so the potential is the form to use there (N.6).

### D.3 Sources

A learned source is a learned map whose output is a tendency: an `n`-form
or a 0-form at the sites, added to the graph of a tendency. Two additions
make it useful:

- **Flux form.** A tendency written as `d` of a learned flux conserves
  its total for every `theta`. The flux is an `(n-1)`-form, and the model
  produces its proxy at the sites, so the plan adds
  `ProxyDiscretization`, the linear operator from point values of a proxy
  at cells or vertices to `k`-cochains (the average of the neighbouring
  site values times the cell measure, second order), the counterpart of
  `ProxyReconstruction`, with the whole capability contract.
- **Heads for sources** (E.3): exchange between variables that conserves
  their sum, and limits that keep a tendency from removing more than is
  present.

### D.4 Sites at the points of a star

A coefficient form at cells or vertices is a second-order description of
a smooth coefficient (piecewise constant or multilinear), whatever the
order of the star. For a static smooth learned field `K_theta(x)` with a
star of order 4 or 6, the model can instead be evaluated at the points
where that star samples its material (the quadrature points of the
Galerkin star, the staggered points of the collocation star), in batches,
as `Material::from_function` is evaluated point by point today; the star
then returns `cbar` at those points. This keeps the order for learned
fields of the coordinates. Inputs that depend on the state would need
samplers of matching order and are not planned (N.2).

## E. Structure by construction

Guarantees come from the parameterization, never from a check that can
reject. Heads map the unconstrained raw output `z` of the model to an
admissible value, so `theta` is unconstrained and an optimizer needs no
bounds.

### E.1 Coefficient heads

| Head | Map | Guarantee |
|---|---|---|
| `Positive` | `k = k_min + softplus(z)` | `k > k_min >= 0` |
| `Bounded` | `k = k_min + (k_max - k_min) sigmoid(z)` | `k_min < k < k_max` |
| `PositiveDiagonal` | one of the above per component | diagonal tensor, positive |
| `Spd` | `K = L L^T + k_min I`, `L` lower triangular with a `softplus` diagonal | symmetric by storage (the upper triangle), eigenvalues above `k_min` |
| `SpdBounded` | `K = Q diag(lambda) Q^T`, `Q` a rotation from 1 (2D) or 3 (3D) raw outputs, `lambda` through `Bounded` | eigenvalues in `(k_min, k_max)`, so a bounded anisotropy ratio |

The raw output count of `Spd` is `n(n+1)/2`, the component count of a full
tensor. Tensors are Cartesian components, as `Material` defines them. The
reciprocal coefficient is a node (D.1). Every head reports its bounds;
`MaterialHodgeStar` passes them on, so a downstream code can bound a wave
speed or a diffusion number for its time step, and an unbounded head says
so.

### E.2 Energy heads

- `Convex`: an input-convex network (Amos, Xu and Kolter,
  arXiv:1609.07152): convex non-decreasing activations and non-negative
  weights on the hidden path, the latter parameterized (`W = softplus(V)`)
  so that `theta` stays unconstrained. With `StronglyConvex(mu)` it adds
  `mu |f|^2 / 2`. Convexity of an internal energy in its arguments is what
  gives a positive heat capacity and a real sound speed.
- `Normalized(f0)`: `e(f) - e(f0) - e_f(f0) . (f - f0)`, a correction with
  zero value and zero gradient at a reference state, so a learned term
  leaves a known rest state exactly at rest.
- Partial convexity (convex in some inputs only) follows the same pattern.

### E.3 Source heads

- `Exchange(A)`: the output is `A z` with a fixed matrix `A` whose columns
  lie in the null space of the conserved combinations (column sums zero
  for a conserved total). Exchange between species then conserves the
  total cell by cell, to round-off.
- `Limited(q, tau)`: a tendency that cannot remove more than `q / tau` of
  a non-negative quantity `q`.

Properties that a head cannot give (an entropy inequality for an arbitrary
source, for example) are penalty terms in a loss and belong to the
training code.

### E.4 What the stars guarantee for an admissible coefficient

`M(c)` is symmetric for every `c`, since every `M_s^ab` is. Positivity:

| Scheme | Learned coefficient | Positive definite |
|---|---|---|
| `Diagonal` | scalar, diagonal tensor (full tensors only where diagonal in the grid frame, so not learned) | for every positive `c`: an average of positive values is positive |
| `Galerkin`, orders 2, 4, 6 | scalar, diagonal, full | for every admissible `c`, and `k_min M(1) <= M(c) <= k_max M(1)`, so the condition number of the inverse solve is bounded by the head |
| `DiscreteGeometric` | scalar, diagonal, full | for every admissible `c` |
| `Collocation`, stencils `Collocated` and `Split` | scalar, diagonal, full | by construction of the stencil, to be confirmed with tensors in step 2 |
| `MetricAveraged`; `Collocation` with `Averaged` | scalar on orthogonal geometries | only while the diagonal-dominance check passes; a rough or anisotropic coefficient on a skewed grid can fail it |
| `HighOrder` at orders 4 and 6, `BoundaryHodgeStar` | none | they take no material today |

For the two schemes with a check, a coefficient that changes would need
the check at every refresh, and a refresh could fail in the middle of a
run. N.4 recommends not offering them for learned coefficients except on
orthogonal geometries, where they need no check.

Independently of `theta`: `star star = +-1` (one direction is the inverse
of the other), the codifferential built from the two-argument stars is
the exact adjoint of `d` in the inner product of `c`, and everything
topological is untouched.

### E.5 Tests of the guarantees

Property tests with random and adversarial `theta` (large weights, heavy
tails) and inputs: every head output is admissible at every site, `M(c)`
is symmetric to round-off and its Rayleigh quotients lie between the
head's bounds, the identities above hold, and a conjugate-gradient solve
with the star converges.

## F. Derivatives

### F.1 Rules for the new nodes

| Node | Kind | Rule |
|---|---|---|
| `learned(model, theta, f...)` | nonlinear, pointwise in the sites | C.5; closed: the derivative of a learned map is a learned map |
| diamond average `c -> wbar` | linear or smooth, a small stencil | kernel and transposed kernel |
| reciprocal `c -> c^{-1}` | pointwise | `rdot = -r cdot r` |
| `MaterialHodgeStar`, sparse direction | bilinear in `(c, x)` | partial transposes (D.1), closed set of three |
| `MaterialHodgeStar`, inverse direction | solve | the solve rule with `M(r)` |
| `ProxyDiscretization` | linear | transpose kernel |
| `integral` of a learned density | scalar | adjoint seeded with 1 |

Every rule is a node again, so the transformations of the differentiation
plan compose through learned parts to the order the model declares.

### F.2 How libtorch computes each product

- **Value:** a forward pass without a graph.
- **Adjoint** (in `f` and `theta` at once): one reverse pass,
  `torch::autograd::grad({y}, {f, parameters...}, {ybar})`.
- **Tangent:** either forward-mode automatic differentiation with dual
  tensors (`torch::autograd::forward_ad::enter_dual_level`, `_make_dual`,
  `_unpack_dual`; present in the C++ headers of libtorch 2.15) or the
  double-reverse construction (the reverse pass with a dummy covector
  `v`, differentiated in `v`), which needs only reverse mode. N.9.
- **Second-order adjoint:** a reverse pass with `create_graph`, then a
  second reverse pass of its contraction with the direction.
- **Energy maps** nest one level deeper: the gradient map is itself a
  reverse pass, so its adjoint is a double and its second-order adjoint a
  triple reverse pass.
- **Local Jacobians and Hessians:** `min(C, F)` passes for `N_f`, `F` for
  `e_ff`, per linearization point.

No graph is kept between calls. A derivative at a point recomputes the
forward pass there, except when value and derivative are outputs of one
multi-output composed operator, which shares it (the kernel plan's H.6
has the same rule).

### F.3 Exactness

`Model::differentiability()` reports the order and the
`DerivativeQuality`: `Exact` for smooth activations in double precision;
`Piecewise` for `relu`, `abs`, `max` and similar; `None` beyond the order
the backend supports. A model evaluated in single precision (G.4) is
exact in that arithmetic and is flagged, since Taylor and dot-product
tests then stop at about `1e-6`.

### F.4 Keeping a static model out of the time loop

For a static coefficient `c = N(theta; x)` inside a time integration, the
adjoint of each step contributes `cbar_n`, and the gradient is
`thetabar = N_theta^T (sum_n cbar_n)` because the adjoint is linear in
its covector. The downstream integrator therefore declares `c` (the
static interior node of C.5) as the quantity its `mu` accumulates at,
and applies `adjoint(c, cbar, {theta})` once after the backward run. The
network is evaluated once per `theta` and differentiated once per
gradient, whatever the number of steps. For second order the same holds
with the tangent `cdot = N_theta thetadot` computed once before the run.

### F.5 Cost per run, in model calls

| Regime | Forward run | Adjoint run |
|---|---|---|
| static coefficient or field | one evaluation per `theta` | one reverse pass per gradient |
| state-dependent coefficient, source | one evaluation per operator evaluation | one evaluation and one reverse pass per adjoint evaluation |
| energy | one evaluation and one reverse pass per gradient of `H` | a double reverse pass per adjoint evaluation |
| implicit stages | one local Jacobian per linearization point; none inside the Krylov loop | the same |

The cost of one call per site against the cost of the surrounding
kernels is measured in step 1; it decides how much section H matters.

### F.6 Checks

`check_jacobian`, `check_adjoint` and `check_second_derivative` of the
differentiation plan apply to graphs with learned nodes unchanged, with
`theta` as one of the leaves. `learn::check_model` runs them on a model
alone, against finite differences in `theta` and in the inputs.

## G. The libtorch integration

Facts below were checked against PyTorch 2.15 (released 2026-10-28) and
its headers on 2026-12-11; step 1 verifies them in a build.

### G.1 Dependency and build

- **Optional.** `DECLIB_ENABLE_TORCH` (default `OFF`),
  `find_package(Torch REQUIRED)`. Everything of sections C to F that does
  not name a network (the node, the heads, `AnalyticModel`, `FieldModel`,
  the two-argument stars, `ProxyDiscretization`) is in the core library
  and is built and tested without libtorch.
- **A separate target.** The libtorch code is `declib_learn`
  (`DecLib::learn`), so `libdeclib` has no libtorch symbols.
  `learn::Model` and the node are declared in headers that include no
  libtorch header; one header, `declib/learn/torch.hpp`, is for users who
  hand over a `torch::nn::Module` or tensors. libtorch and PETSc headers
  meet only in the translation units of the bridge.
- **Versions.** libtorch has no stable C++ ABI between releases outside
  its `torch::stable` subset, so a build is tied to the exact version it
  was configured with; `DecLibConfig.cmake` records it and calls
  `find_dependency(Torch)`. The libtorch headers require C++20, which is
  the library's standard. Minimum version: N.12.
- **Threads.** libtorch calls are made from the host thread between
  Kokkos kernels, never inside a parallel region. Its intra-op pool is
  set to one thread per rank under MPI by default, with an option to give
  it the Kokkos concurrency. The official CPU binaries bundle their own
  OpenMP runtime next to the compiler's one that Kokkos uses; step 1
  checks that the two coexist in the test suite on 1, 2 and 4 ranks.
- **Devices.** With Kokkos on CUDA, a CUDA build of libtorch against the
  same toolkit (the 2.14 binaries were built for CUDA 12.6, 13.0 and
  13.2); with HIP, a ROCm build; with SYCL or OpenMP target, no matching
  libtorch, so the batches pass through host memory. The device index of a rank follows
  PETSc's.
- **Where libtorch comes from.** CI downloads the official CPU archive
  from `download.pytorch.org` and caches it. That host is not reachable
  from the cloud sessions of this project, and the Linux wheel on PyPI is
  the CUDA build (539 MB without its NVIDIA libraries), so the CPU
  libtorch is added to the `petsc-cache` release and installed by
  `tools/cloud-setup.sh` under `/opt/libtorch` (N.12). HPC machines build
  it from source or through Spack.

### G.2 Where a `TorchModel` comes from

1. **Built-in modules**, written with the C++ frontend (`torch::nn`): a
   multilayer perceptron (widths, activation) and an input-convex
   network, with the heads of section E, built from an options struct.
   A C++ code configured from YAML needs no Python to create or train
   one, and the full autograd, including double and triple reverse
   passes, is available.
2. **A module exported from Python.** Two routes exist:
   - `torch.export` and AOTInductor: a compiled package (`.pt2`) loaded
     with `torch::inductor::AOTIModelPackageLoader`. This is the route
     PyTorch supports for deployment without Python. It runs inference
     only, with no autograd through the package, so the export step
     writes the derivative products as entry points of their own (value,
     adjoint, tangent, second-order adjoint), built in Python with
     `torch.func` and with `theta` as an input tensor so that new
     parameters need no recompilation.
   - TorchScript (`torch.jit.script`, `torch::jit::load`): autograd works
     through a loaded module in C++. TorchScript has been deprecated
     since 2.10 and warns visibly since 2.14; it still ships in 2.15 and
     no removal version is announced.
3. **A Python module in the same process** (`PythonModel`, G.6).

Recommended (N.8): the built-in modules first, since they cover the
networks these uses need and have no export step; AOTInductor for custom
architectures; TorchScript accepted while libtorch ships it, documented
as deprecated.

### G.3 Parameters

The PETSc vector of the `GlobalSpace` leaf is the truth. `TorchModel`
copies it into the module's parameters when the leaf's state changes
(`torch::nn::utils::vector_to_parameters`) and writes `thetabar` back
after the reduction over ranks. The layout of C.4 is that of
`named_parameters()`: the names are libtorch's keys (`layers.0.weight`),
the shapes those of the tensors, the offsets their running sum, and
each block is the tensor flattened row-major, which is what
`parameters_to_vector` produces. A head with parameters of its own (the
raw weights `V` behind `W = softplus(V)` of the convex network) lists
the raw tensors, since those are what is trained. An `AnalyticModel`
names its parameters when it is built. Initial values come from a seed
(the same on every rank) or a file; loading parameters whose saved
layout differs from the model's throws, naming the first tensor that
differs.

### G.4 Data: Kokkos and PETSc to libtorch and back

- **Batches.** A gather kernel writes the input columns of the owned
  sites into a contiguous `[N, F]` row-major buffer (a `Kokkos::View`
  with `LayoutRight`, in the memory space of the forms). It is needed in
  any case, because a `DMStag` vector interleaves its strata.
  `at::from_blob(pointer, {N, F}, deleter, options, target_device)` wraps
  that memory as a tensor without a copy, on the host or on a device. The
  output tensor is read through an unmanaged view of
  `tensor.data_ptr<double>()` by a scatter kernel that applies the
  measure scaling of `n`-forms. One gather and one scatter per call, both
  Kokkos kernels, no host round trip when Kokkos and libtorch share the
  device.
- **Precision.** Double by default: it is `PetscScalar`, and derivative
  checks need it. `Precision::Single` casts the batch, evaluates in
  single precision and casts back, for throughput on GPUs (N.10).
- **Memory.** `batch_size` bounds the size of one call; the memory of a
  reverse pass grows with batch size, width, depth and order.
- **DLPack** (`at::toDLPack`, `at::fromDLPack`; `Vec.toDLPack` in
  petsc4py) for exchanges with Python.

### G.5 MPI

Each rank evaluates its owned sites with the same parameters. Results do
not depend on the partition beyond round-off (batched linear algebra does
not sum in a fixed order across batch shapes), so tests compare rank
counts with a relative tolerance of `1e-12` and not bit for bit.

### G.6 Python

- `declib.learn` mirrors the C++ interface. The libtorch part is a
  second extension module, `declib._learn`, so `import declib` does not
  need `torch`.
- `declib._learn` links the libtorch **inside the installed `torch`
  package** (`torch.utils.cmake_prefix_path`), so the C++ side and
  Python's `torch` are one libtorch in the process; two copies in one
  process do not work. It checks at import that `torch.__version__` is
  the version it was built with. Tensors cross the boundary as
  `torch.Tensor` through libtorch's own pybind11 casters, without a copy.
- `PythonModel`: any `torch.nn.Module`. The node calls back into Python
  with batch tensors, and the derivative products are `torch.func` calls
  there. Fully flexible, for prototyping; it holds the interpreter lock
  and is opaque to everything else, as Python-defined operators are.
- `declib.learn.export(module, path)` writes what C++ loads (G.2), with
  the description of inputs, outputs, head, normalization and parameter
  order.
- `declib.learn.as_torch_function(op)` wraps a `ComposedOperator` or a
  functional as a `torch.autograd.Function` (forward is `apply`, backward
  the adjoint product), with `theta` a `torch.nn.Parameter` that shares
  memory with the PETSc vector. A Python training loop can then use
  `torch.optim` and torch-side loss terms around a DecLib++ model. It
  needs only the adjoint products, so it is generic and lives here; the
  loop does not (N.15).

### G.7 Saving

`theta` is a form of a `GlobalSpace` and goes through `CheckpointFile`
like any form. The model description (backend, architecture options or
the hash of the exported file, head, normalization, precision, libtorch
version, and the parameter layout of C.4: name, shape and offset of
every tensor) is stored as attributes next to it, and is part of the
node's name and cache key.

## H. Fit with the kernel plan

- **A `TorchModel` node is opaque**: it ends a fusion group, and its
  inputs and outputs are materialized, which they are anyway. The gather
  and the scatter around it are statements and fuse with their
  neighbours.
- **What does lower:** the two-argument diagonal star with its diamond
  average, the reciprocal, `ProxyDiscretization`, the heads when they
  follow an `AnalyticModel`, and the local Jacobians and Hessians, which
  are coefficient fields that generated kernels read. The linearization
  of a learned closure then fuses like any pointwise node.
- **Networks as kernels.** A multilayer perceptron is a pointwise chain.
  The built-in architectures can be written in the scalar DAG of the
  kernel plan, with `theta` as a run-time table: the value and the
  derivatives in the inputs are generated by the statement-level rules,
  and `thetabar` is a reduction over the sites with `P` outputs. A
  network evaluated that way needs no libtorch at run time, fuses with
  the physics around it and runs on every Kokkos backend; libtorch stays
  the reference it is tested against and the backend for everything
  else. Before the kernel compiler exists, `AnalyticModel` with a fixed
  small network gives the same in a hand-written kernel. Whether this is
  worth building is decided by the measurements of step 1 (N.17).
- **Matrix-free two-argument stars.** The application `(c, x) -> y` of
  the Galerkin star rests on the Kokkos cell-integral kernel of the MGD
  plan's step 4b, and the collocation star on its factored form; both are
  written in the stencil language when it exists, as the kernel plan's
  N.23 already asks.

## I. Interfaces

```cpp
namespace declib::learn {

class Model {                                   // no libtorch in this header
public:
    int inputs() const;  int outputs() const;  PetscInt parameters() const;
    Head head() const;                          // with its bounds
    Differentiability differentiability() const;
    Precision precision() const;
    struct ParameterTensor { std::string name; std::vector<PetscInt> shape; PetscInt offset; };
    std::vector<ParameterTensor> parameter_layout() const;   // contiguous blocks of theta, row-major, saved
    void get_parameters(Vec theta) const;
    void set_parameters(Vec theta);
    // batched products on N sites, in the memory space of the forms
    void evaluate(Batch f, Batch y) const;
    void tangent(Batch f, Batch fdot, Vec thetadot, Batch ydot) const;
    void adjoint(Batch f, Batch ybar, Batch fbar, Vec thetabar) const;
    void second_order_adjoint(/* f, fdot, thetadot, ybar, ybardot -> fbardot, thetabardot */) const;
    void input_jacobian(Batch f, Batch J) const;             // C x F per site
    std::shared_ptr<const Model> input_gradient() const;     // scalar outputs: f -> de/df
    std::string describe() const;
};

Expr learned(std::shared_ptr<const Model> model, Expr theta, std::vector<Expr> inputs, SpacePtr range);
Expr coordinates(SpacePtr sites);

struct MlpOptions { std::vector<int> hidden; Activation activation; Head head; Precision precision; /* ... */ };
std::shared_ptr<Model> mlp(int inputs, int outputs, const MlpOptions& options);        // declib_learn
std::shared_ptr<Model> load(const std::string& path);                                   // exported modules
template <class F> std::shared_ptr<Model> analytic(int inputs, int outputs, PetscInt parameters, F f, Head head);
std::shared_ptr<Model> field(SpacePtr sites, int components, Head head);

} // namespace declib::learn

class MaterialHodgeStar {                        // (c, x) -> star_c x
public:
    static std::shared_ptr<const MaterialHodgeStar> create(SpacePtr domain, HodgeOptions options = {},
                                                           MaterialOptions material = {});
    Expr operator()(const Expr& c, const Expr& x) const;
    OpPtr fix_left(const Form& c) const;         // the linear star of today, refreshed when c changes
    bool is_bilinear() const;                    // true for the sparse direction
    Bounds bounds(const learn::Head& head) const;
};
```

Python mirrors all of it under `declib.learn` and `declib.MaterialHodgeStar`.

A complete small example, a learned permittivity in a Hodge Laplacian
problem, as a downstream code would write it:

```cpp
auto model = learn::mlp(n, 1, {.hidden = {32, 32}, .activation = Activation::Tanh, .head = Head::bounded(0.5, 8)});
Form theta_form(GlobalSpace::create(comm, model->parameters()));
model->get_parameters(theta_form.vec());

Expr theta = Expr::parameter(theta_form, "theta");
Expr eps   = learn::learned(model, theta, {learn::coordinates(C0)}, C0);     // static
Expr u     = Expr::argument(V0);
Expr flux  = (*S1)(eps, (*d0)(u));                                           // twisted (n-1)-form eps * grad u
Expr r     = (*dt)(flux) - f;                                                // d of the flux against a twisted n-form f
auto R     = ComposedOperator::create(r, {u});
// The downstream code solves R = 0, evaluates its loss, and asks for
// adjoint(r, lambda, {eps}) and then adjoint(eps, epsbar, {theta}).
```

## J. Tests

Without libtorch (every CI job):

- every rule of F.1 with `AnalyticModel` and `FieldModel`: the contract
  tests, `check_adjoint`, `check_jacobian`, `check_second_derivative`, in
  dimensions 1 to 3, both grid mappings, periodic and bounded grids, on
  1, 2 and 4 ranks;
- `MaterialHodgeStar` for every scheme of E.4: equality with
  `HodgeStar` and `Material::from_form` for a fixed coefficient, the
  partial transposes, the inverse direction, refresh after a change of
  `c`;
- the guarantees of E.5;
- static evaluation: a static node is evaluated once per leaf state, and
  the gradient through the cut of F.4 equals the gradient through the
  whole graph;
- gradient checks of small complete problems: a coefficient in a Poisson
  problem (diagonal and Galerkin stars), a learned energy against finite
  differences, a flux-form source that conserves its total for random
  parameters;
- the parameter layout: blocks contiguous and covering `theta`, the
  round trip through a file, a load with a different layout refused;
- `Restriction` (L.2): `R d = d R` to round-off for every degree, totals
  of `n`-forms preserved, the restricted de Rham map of a field equal to
  its de Rham map on the coarse grid, walls and natural data, the
  refusals, fine and coarse grids on different partitions.

With libtorch (one CI job, CPU):

- `TorchModel` against an `AnalyticModel` of the same perceptron with the
  same weights, value and all products, to round-off;
- derivative checks to order 3, the round trip of `theta`, shaped views
  built from the layout equal to the module's `named_parameters()`,
  invariance under the rank count, save and load, the export routes, single
  precision at its own tolerance;
- pytest with `torch`: `PythonModel`, `export`, `as_torch_function`
  (its backward against `torch.autograd.gradcheck`).

No test asserts that a network learns something, except one example that
runs a few optimizer steps and checks that its loss falls.

## K. Documentation

- A new user-guide page `learned-components.rst`: the learned map, sites,
  inputs, heads and their guarantees, the three uses with C++ and Python
  examples, what is exact for every `theta`, costs, libtorch setup. No
  existing page fits.
- `linear-operators.rst`: the two-argument star, the table of E.4.
- The differentiation page of the differentiation plan: the rules of F.1.
- `products.rst` or the page that holds `ProxyReconstruction`:
  `ProxyDiscretization`.
- `structured-grids.rst`: nested grids and `Restriction`, with a diagram
  of the cells that are summed for each degree and of the odd-ratio rule
  on the dual complex.
- Installation: `DECLIB_ENABLE_TORCH`, versions, devices, threads.
- `AGENTS.md`: rows for `include/declib/learn/`, `src/learn/`, the rule
  that libtorch headers stay in the bridge.
- `docs/developer/testing.rst`, the architecture page, the `README.md`
  status list, examples in `examples/` (C++ and Python).

## L. What downstream codes rely on, and what stays with them

### L.1 Interfaces

Provided here, and written against by GEMINA-DEC's plan:

- `learn::Model` and its constructors from options, so a YAML-configured
  code builds models without Python;
- `learned(...)` as a node, with `theta` in a `GlobalSpace`;
- `MaterialHodgeStar` for the schemes of E.4, with head bounds;
- learned densities inside `ComposedFunctional`, with
  `gradient_expression()`;
- `ProxyDiscretization`, the invariant helpers, the source heads;
- static nodes as cut points of `adjoint` and `tangent`;
- `differentiability()` and `derivative_quality()` through learned nodes,
  to refuse or flag a sensitivity run;
- saving and loading of parameters and model descriptions;
- the parameter layout of C.4 (name, shape and offset of every tensor),
  for optimizers that work on shaped tensors;
- `Restriction` between nested grids (L.2), for reference data from a
  finer run.

### L.2 Restriction of cochains between nested grids

Training against a finer simulation needs its fields on the grid of the
model being trained. The library has no grid transfer operator. This
plan adds the one that is exact for cochains:

```cpp
auto R = Restriction::create(fine_space, coarse_space);   // LinearOperator between two manifolds
```

- **Nested grids.** Same domain, periodicity, grid mapping and
  orientation; every coarse vertex is a fine vertex, with an integer
  ratio per axis (the ratios may differ between axes). The test is the
  one `Material::from_form` already uses for a coefficient given on a
  coarser mesh.
- **Definition.** The value on a coarse `k`-cell is the sum of the fine
  values over the fine `k`-cells that make it up; for 0-forms it is the
  value at the coincident point. It uses orientations and no measures,
  so it is the same on rectilinear and mapped geometries.
- **Exact properties.** `R d = d R`, since a coarse cell is a chain of
  fine cells and the boundary of that chain is the chain of its
  boundary; totals of `n`-forms are preserved, so every conserved
  integral of the fine data is that of the restricted data; and where
  the coarse cells are unions of the fine ones as point sets, `R` maps
  the de Rham map of a field on the fine grid to its de Rham map on the
  coarse grid. That last property holds for rectilinear and analytic
  geometries; with polynomial geometries the two grids interpolate the
  map separately and it holds to the order of the geometry.
- **Forms hosted on the dual complex.** A coarse dual cell is a union of
  fine dual cells only when the ratio is odd, because only then are the
  coarse cell centres fine cell centres. For odd ratios the rule above
  applies, with the half cells at walls included in the unions. For an
  even ratio there is no exact restriction, and building the operator
  throws `TypeError` (N.24). A downstream code whose variables live on
  the dual complex (the fields on dual faces of a Yee layout) therefore
  coarsens by 3 or 5, not by 2 or 4.
- **Boundary data.** Natural data on the extended dual boundary cells is
  restricted by the same rule on the boundary, so a restricted form is
  complete.
- **Bundles and multi-forms.** Componentwise for forms valued in trivial
  bundles, and block by block for a `MultiFormSpace`.
- **MPI.** The two grids are partitioned independently. The operator is
  a rectangular matrix assembled once on the host with global indices,
  as the assembled stars are, and `apply` is a matrix-vector product.
- **Contract.** Action, transpose, assembly, as every linear operator.
  The transpose spreads a coarse covector over the fine cells; it is not
  an interpolation of fields. A prolongation (coarse to fine, of some
  order) is not planned and goes to `TODO.md`.

It serves training data here; it is also the restriction a geometric
multigrid for the Hodge Laplacian would use.

### L.3 What stays downstream

Data sets and observation operators, losses and regularization, the
adjoint of the time integration and its trajectory, the optimizer and
its schedule, batches of runs, and the configuration language for all of
it.

## M. Order of work

Each step is its own pull request on a new branch, run on Chris's go.

1. **Study.** In `tools/studies/learned/`, no library code: a build of
   libtorch 2.15 against the PETSc and Kokkos toolchain (headers,
   OpenMP runtimes, MPI); zero-copy batches on Kokkos views; the cost per
   site of value, adjoint, both tangent constructions and the double
   reverse pass for perceptrons from 2 x 16 to 4 x 64 in both precisions,
   against a hand-written Kokkos kernel of the same network and against a
   diagonal star; the three module sources of G.2 with their
   derivatives; a one-dimensional prototype of the three uses with
   gradient checks. Delivers `FINDINGS.md`, the CPU libtorch in the
   `petsc-cache` release and in `tools/cloud-setup.sh`, and the CI job.
2. **Coefficient forms in stars.** `MaterialHodgeStar` for the schemes of
   E.4 (assembled, with refill), the reciprocal node, the inverse
   direction, refresh, derived operators with coefficient expressions,
   the guarantees table tested. No learning yet. Needs the
   differentiation plan's steps 1 and 2; its step 6 (the diagonal
   two-argument star) is done here or there, whichever runs first.
3. **The learned map without libtorch.** Sites, coordinate and time
   leaves, `learn::Model`, `learned()` with its rules to order 3,
   `AnalyticModel`, `FieldModel`, the coefficient heads, the local
   Jacobian, static nodes and cut points, `theta` in a `GlobalSpace`
   (from the differentiation plan's step 6, or brought forward), the
   parameter layout in the model description.
4. **The libtorch backend.** The CMake option and `declib_learn`,
   `TorchModel` with the built-in perceptron, batches, precision, MPI,
   saving, the CI job, the installation page.
5. **Learned energies.** `input_gradient()`, learned densities in
   `ComposedFunctional` (needs the differentiation plan's step 3), the
   input-convex module and the energy heads, the local Hessian, an
   example against an analytic energy.
6. **Learned sources.** `ProxyDiscretization`, the invariant helpers, the
   source heads, a flux-form example.
7. **Python.** `declib.learn`, `declib._learn` against the wheel's
   libtorch, `PythonModel`, `export` with the AOTInductor entry points
   (and TorchScript), `as_torch_function`, DLPack.
8. **Fast paths.** Matrix-free two-argument Galerkin and collocation
   stars for state-dependent coefficients; lowering of the new nodes in
   the kernel plan's compiler; networks as kernels if step 1 says so;
   star-point sites for static fields with high-order stars.
9. **Restriction between nested grids.** `Restriction` (L.2) with its
   contract tests, its Python mirror and its section in the user guide.
10. **Wrap-up.** The documentation page completed, examples, the
    `README.md` status, remaining items in `TODO.md`, this file kept in
    `plans/` and marked finished at the top.

Steps 2 and 3 are independent of each other. Step 4 needs 3; steps 5 and
6 need 3 (and 4 for their libtorch tests); step 7 needs 4; step 8 needs
the kernel plan's steps 1 to 3 and the MGD plan's step 4b. Step 9
depends on nothing else in this plan or in the two open plans and can
run at any time; GEMINA-DEC needs it for training on coarsened reference
data.

What each downstream use can start on: a static material in an elliptic
or Maxwell problem after steps 2 to 4; data-driven Hamiltonians after
step 5; pointwise forcings after step 4 and flux-form ones after step 6.

## N. Open questions, with recommendations

1. **One mechanism.** A single learned-map node that serves materials,
   energy densities, sources and dissipation coefficients, or machinery
   specific to Hodge star materials?
   *Recommended: the single node. The three uses differ only in where
   the output goes, and the star-specific work (D.1) is needed either
   way.*
2. **Sites.** Cells and vertices first, with coefficients read through
   the two existing readings of `Material::from_form` (second order in
   the coefficient), and the sample points of a star only for static
   fields with high-order stars, in step 8?
   *Recommended: yes. For closures and constitutive laws the model error
   dominates a second-order sampling error, and one coefficient form then
   serves every scheme.*
3. **Who owns the parameters.** The PETSc vector of a `GlobalSpace` leaf
   as the truth, copied into the module when it changes, or parameters
   owned by libtorch and wrapped as a vector?
   *Recommended: the PETSc vector. Optimizers, checkpoints and mixed
   controls already work on it, and the copy is `P` numbers per
   optimizer iteration.*
4. **Which stars take a changing coefficient.** All schemes that are
   positive definite by construction (`Diagonal`, `Galerkin`,
   `DiscreteGeometric`, `Collocation` with `Collocated` or `Split`), and
   `MetricAveraged` and `Collocation` with `Averaged` only on orthogonal
   geometries, where they need no check?
   *Recommended: yes. On skewed grids those two would need their
   positivity check at every refresh, and a refresh could fail in the
   middle of a training; building the star with a learned coefficient
   there throws `TypeError`.*
5. **The positive definite head.** Cholesky with a floor as the default,
   the spectral form with bounded eigenvalues as the option?
   *Recommended: yes. The Cholesky form has as many raw outputs as the
   tensor has components and no trigonometry; the spectral form is for
   when an upper bound or an anisotropy bound is wanted.*
6. **State-dependent coefficients in Hamiltonian models.** Steer
   nonlinear constitutive relations of an energy to learned densities
   (D.2), and keep state-dependent coefficients (D.1) for dissipative
   operators and models without a Hamiltonian?
   *Recommended: yes, as documentation and examples; the library does not
   forbid either.*
7. **State-dependent coefficients in assembled stars.** Refill at every
   evaluation from step 2 on (correct, slow), with the matrix-free
   application in step 8; or require the matrix-free path before
   state-dependent coefficients are offered for the Galerkin and
   collocation stars?
   *Recommended: refill first. The diagonal star is a kernel from the
   start, and the refill path is the reference the matrix-free one is
   tested against.*
8. **Where networks come from.** Built-in C++ modules first, AOTInductor
   packages with exported derivative entry points for custom
   architectures, TorchScript while libtorch ships it?
   *Recommended: yes, in that order of priority. TorchScript is the only
   export route with autograd in C++, but it is deprecated; the built-in
   modules do not depend on either export route.*
9. **Tangents.** Forward-mode dual tensors or the double-reverse
   construction as the default?
   *Recommended: decide by the measurements of step 1; the double-reverse
   construction until then, since it needs only what the adjoint needs.*
10. **Precision.** Double by default, single as an option per model?
    *Recommended: yes.*
11. **Local Jacobians and Hessians.** Store them per site at a
    linearization point so that Krylov iterations and assembled
    Jacobians never call the model?
    *Recommended: yes; `C x F` numbers per site is small next to a
    state, and it is what lets the kernel compiler fuse linearizations.*
12. **libtorch version and source.** Minimum 2.15 (its headers and the
    functions named in G were checked there), the exact version pinned
    per build, and the CPU build carried in the `petsc-cache` release for
    cloud sessions; or allow `download.pytorch.org` in the cloud
    environment's network settings instead?
    *Recommended: 2.15, pinned, in the cache release. The cache keeps
    sessions independent of an outside host, and CI can still download
    directly.*
13. **Packaging.** A separate `declib_learn` target and no libtorch
    header in the public headers except `declib/learn/torch.hpp`?
    *Recommended: yes. A build without libtorch loses nothing but the
    networks, and compile times of users who do not learn anything stay
    as they are.*
14. **Python.** A second extension module linked to the libtorch of the
    installed `torch` package, with a version check at import, and
    `PythonModel` callbacks?
    *Recommended: yes. It is the only arrangement in which Python's
    `torch` and the C++ side can exchange tensors in one process.*
15. **`as_torch_function`.** Provide the generic wrapper here, so that a
    Python training loop can treat a DecLib++ operator or a downstream
    reduced functional as a torch function, or leave all torch-side
    training glue to downstream codes?
    *Recommended: provide it. It needs only adjoint products and is the
    same for every downstream code.*
16. **Non-local models.** Neighbourhood inputs through gather nodes and
    a pointwise model, with no convolutional or graph layers as objects
    of the library?
    *Recommended: yes for now; a patch of a few neighbours covers
    gradient-dependent closures. Record the layer types in `TODO.md`.*
17. **Networks as kernels.** Plan it in step 8 behind the kernel plan,
    and decide after step 1 measures the cost of a libtorch call per
    site against a hand-written kernel?
    *Recommended: yes. If a state-dependent closure through libtorch
    costs many times the tendency around it, this is the path for
    production runs.*
18. **Field parameters.** `FieldModel` (one raw value per site, the head
    on top) in step 3?
    *Recommended: yes. It is the simplest learned coefficient, it is the
    data-driven exterior calculus case, and it tests everything but the
    network.*
19. **Frame indifference.** Invariant helpers as inputs now (step 6),
    tensor outputs built from an equivariant basis later?
    *Recommended: yes; the tensor-basis head goes to `TODO.md`.*
20. **Boundaries.** Learned coefficients in `BoundaryHodgeStar` and
    learned boundary data are out of this plan?
    *Recommended: yes. `BoundaryHodgeStar` has no material at all yet
    (`TODO.md`, "Material boundary star"), and the differentiation plan
    leaves boundary data out as an input.*
21. **Dependence on the two open plans.** If the differentiation plan
    keeps numeric sweeps instead of graph transformations (its P.1), the
    rules of F.1 become per-node sweep rules and the closure of C.5 and
    D.2 is implemented inside the node; if `GlobalSpace` is not adopted
    (its P.6), `theta` needs a space of its own here. Proceed on the
    recommendations of both plans?
    *Recommended: yes, and start with steps 1 to 3, which depend on them
    least.*
22. **Names.** Namespace `declib::learn`, `learn::Model`, `learned()`,
    `MaterialHodgeStar`, `ProxyDiscretization`, `Sites`, `Head`,
    `DECLIB_ENABLE_TORCH`, target `DecLib::learn`, page
    `learned-components.rst`, `Restriction`.
    *Recommended: as written.*
23. **Parameter layout.** The model description lists every parameter
    tensor with its name, shape and offset in `theta` (C.4), fixed for
    the life of the model and saved with it, so that downstream
    optimizers can take shaped views of the control vector?
    *Recommended: yes. GEMINA-DEC's plan needs it for Shampoo and SOAP,
    it costs a list of a few entries, and it makes parameter files
    self-describing.*
24. **Restriction between nested grids.** Add the exact cochain
    restriction of L.2 as step 9, for any integer ratio on the primal
    complex and odd ratios on the dual complex, and refuse even ratios
    there; or also offer an approximate restriction (half weights for
    the fine dual cells a coarse dual face cuts) for even ratios?
    *Recommended: exact only. An approximate restriction no longer
    commutes with d or preserves totals cell by cell, which is the
    reason to restrict cochains at all, and an odd ratio is always
    available. No prolongation for now.*
