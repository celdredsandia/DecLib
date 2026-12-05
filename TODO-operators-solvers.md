# Plan: composed operators, multi-form spaces, and linear and nonlinear solvers

This file is a plan, not documentation. It describes the classes to add, how
they build on the operators that exist now, how they are tested and
documented, and the decisions Chris made on it (section L). When the work is done this file is
deleted and the matching item of `TODO.md` is removed.

Scope, as requested:

1. **`ComposedOperator`**: combine any number of linear, bilinear and
   nonlinear operators into a new operator, with exact Jacobians (and
   approximate ones where that is useful), so that composed operators can be
   used in the problems of items 3 and 4.
2. **`MultiForm`, `MultiFormSpace`, `MultiOperator`**: the DEC analogues of
   mixed function spaces and the block operators that act on them, using
   PETSc's `MATNEST` where it fits.
3. **`NonlinearProblem`, `NonlinearSolver`** on top of PETSc `SNES`.
4. **`LinearProblem`, `LinearSolver`** on top of PETSc `KSP`, with a special
   case for an identity (or diagonal) left-hand side, so that explicit time
   stepping costs one operator evaluation per stage and no Krylov solve.

Added in Chris's review: public pointwise algebra and special functions on
forms (B.6), and a capability contract under which every operator provides
its action, adjoint action, assembly, adjoint assembly, Jacobian and
Jacobian adjoint, assembled and matrix-free (C.5).

Contents

- A. What exists now
- B. `ComposedOperator` (item 1)
- C. Jacobians and approximate Jacobians (item 1), and the capability
  contract (C.5): actions, adjoints, assembly and Jacobians for every operator
- D. `MultiFormSpace`, `MultiForm`, `MultiOperator` (item 2)
- E. `LinearProblem`, `LinearSolver` (item 4)
- F. `NonlinearProblem`, `NonlinearSolver` (item 3)
- G. Boundary conditions in problems
- H. Python interface
- I. Tests
- J. Documentation and examples
- K. Order of work
- L. Decisions (confirmed by Chris on 2026-12-04)

---

## A. What exists now

The plan keeps every existing class and builds on it. What the new pieces
rely on:

- **`LinearOperator`** (`operators/linear_operator.hpp`): `apply`,
  `apply_add`, `apply_transpose`, `pairing_adjoint`, `shell()` (`MATSHELL`),
  `assemble(MatType)`, `is_diagonal()`, a cached matrix keyed on
  `cache_key()`. Lazy algebra: `A * B` (`Compose`), `A + B`, `A - B`,
  `a * A` (`Combination`, `Scaled`), `transpose`, `identity`, and
  `inverse(A, KSPOptions)` (`Inverse`, exact for diagonal operators,
  otherwise a private `KSP` per inverse). `Compose::assemble` uses
  `MatDiagonalScale` when one side is diagonal and `MatMatMult` with
  `MAT_INITIAL_MATRIX` otherwise, so every reassembly redoes the symbolic
  product.
- **`BilinearOperator`** (`operators/bilinear_operator.hpp`): `apply`,
  `fix_left(a)`, `fix_right(b)` (both hold the form by reference, and their
  `cache_key()` follows `Form::state()`). Concrete: `Wedge` (cup product) and
  `InteriorProduct`, whose WENO schemes are *not* bilinear
  (`InteriorScheme::is_bilinear()` is false) and which offers
  `linearization(X, alpha)`, the reconstruction frozen at `(X, alpha)`.
- **`NonlinearOperator`** (`operators/nonlinear_operator.hpp`): `apply`,
  `jacobian(x)` (holds `x` by reference), and `attach(snes, b)`, which
  installs the residual `R(x) = sigma x + tau F(x) - b` on a user's `SNES`
  through `SnesResidual`. The Jacobian handed to `SNES` is assembled.
- **`LieDerivative`** (`operators/derived.hpp`): a hand-written composition
  `d i_X alpha + i_X d alpha` whose `jacobian()` is a `LieLinearization`:
  the Picard linearization, which stores `d alpha` as an intermediate form
  and refreshes it when `alpha.state()` changes. This is exactly the
  machinery `ComposedOperator` generalizes.
- **Derived linear operators** (`codifferential`, `hodge_laplacian`,
  `mass`, `lie_derivative`) are already compositions through the
  `LinearOperator` algebra and need no change.
- **`Functional`**: value and gradient in the dual space; not part of this
  plan except where noted.
- **Essential conditions**: `FormSpace::with_essential()`,
  `apply_essential(space, A, x, b)` (`MatZeroRowsColumns` on an assembled
  matrix), `boundary_projection()`.
- **Natural boundary data**: lives in the ghost layer of a `Form`'s local
  vector (`Form::set_boundary_values`), so applying an operator is affine
  and matrices hold only the linear part; `Form::boundary_lift()` gives the
  rest. Forms that wrap PETSc vectors (`Form::view_of`) have *zero* boundary
  data. Inside a `MATSHELL` that is the documented convention (matrices
  hold the linear part); inside `SnesResidual` it silently drops the
  boundary data from the residual. Section G fixes this for the new
  problems, with `Form::copy_boundary_values_from` (added in step 1).
- **Python**: `declib.operators` mirrors these classes; Python subclasses of
  `NonlinearOperator` work, and `NonlinearOperator.attach` is implemented in
  Python with petsc4py callbacks.

## B. `ComposedOperator` (item 1)

### B.1 Idea

A composed operator is a directed acyclic graph whose leaves are
*arguments* (the unknowns) and *parameters* (forms held by reference, such as
a vector field `X`), and whose nodes apply an existing operator:

| Node | Value | Linear in its inputs? |
|---|---|---|
| `A(x)` for a `LinearOperator` A | `A x` | yes |
| `B(a, b)` for a `BilinearOperator` B | `B(a, b)` | in each input separately, when `B` is bilinear |
| `F(x)` for a `NonlinearOperator` F | `F(x)` | no |
| `a * x`, `x + y`, `x - y` | linear combination | yes |

The graph is built with a small expression type, `declib::Expr`, so that
composed operators read like the mathematics:

```cpp
using namespace declib;

// Nonlinear advection of a twisted n-form density h by a velocity u that
// is itself an unknown (sketch): two arguments, one bilinear node.
auto u = Expr::argument(Vflux, "u");   // twisted (n-1)-form flux
auto h = Expr::argument(Vn, "h");      // twisted n-form density
auto f = Expr::parameter(forcing);     // held by reference
Expr rhs_h = -d_dual(ip(u, h));        // ip: InteriorProduct (bilinear in u and h)
Expr rhs_u = -nu * lap(u) + f;         // linear in u, constant part f

auto G = ComposedOperator::create({rhs_u, rhs_h}, {u, h});
```

and, for the simplest case, a Lie derivative that matches `LieDerivative`:

```cpp
auto a = Expr::argument(Vk);
auto X = Expr::parameter(flux);
auto L = ComposedOperator::create({ d(ik(X, a)) + ik1(X, d(a)) }, {a});
```

`Expr` is a shared handle to a node. It knows the `FormSpace` of its value,
and every node checks the spaces of its inputs when it is built, throwing
`TypeError` there (not at apply time), as `AGENTS.md` requires. Operator
call syntax `A(x)` on an `Expr` builds a node; on a `Form` it still applies
the operator, so existing code is unaffected.

### B.2 Class

```cpp
class ComposedOperator : public std::enable_shared_from_this<ComposedOperator> {
public:
    static std::shared_ptr<const ComposedOperator>
    create(std::vector<Expr> outputs, std::vector<Expr> arguments, std::string name = {});

    const MultiSpacePtr& domain() const noexcept;   // one component per argument
    const MultiSpacePtr& range() const noexcept;    // one component per output

    void apply(const MultiForm& x, MultiForm& y) const;
    void apply(const Form& x, Form& y) const;        // single argument and output

    // Linearization at x, block (i, j) = d output_i / d argument_j (section C).
    MultiOpPtr jacobian(const MultiForm& x, Linearization kind = Linearization::Exact) const;
    OpPtr      jacobian(const Form& x, Linearization kind = Linearization::Exact) const;

    // Structure found by analysing the graph (B.3).
    Structure structure() const noexcept;   // Linear, Affine, Bilinear, Nonlinear
    bool has_exact_jacobian() const noexcept;

    // Views as the existing operator kinds, when the structure allows.
    OpPtr        as_linear() const;      // throws TypeError unless Linear, one argument
    BilinearPtr  as_bilinear() const;    // throws TypeError unless Bilinear in two arguments
    NonlinearPtr as_nonlinear() const;   // one argument and one output; always possible
};
```

`ComposedOperator` is its own class over `MultiFormSpace`s rather than a
subclass of `NonlinearOperator`, because it may have several arguments and
outputs. A one-argument, one-output composed operator converts losslessly
to the existing kinds through `as_linear()`, `as_bilinear()` and
`as_nonlinear()`, so it can be passed anywhere a `LinearOperator`,
`BilinearOperator` or `NonlinearOperator` is accepted today (and
`NonlinearProblem` accepts it directly). A single `FormSpace` is a
one-component `MultiFormSpace` (section D), so nothing is lost in the
single-space case.

### B.3 Structure analysis

Each node records, for every argument, its polynomial degree (0, 1, 2 or
"nonlinear") and whether it has a part that does not depend on the
arguments (a parameter-only branch). Rules: linear nodes and linear
combinations keep degrees (a sum takes the maximum and becomes affine when
degrees differ); a bilinear node adds the degrees of its two inputs, and a
non-bilinear `BilinearOperator` (WENO `InteriorProduct`) acts as nonlinear
in its second input; a nonlinear node makes everything below it nonlinear.

- **Linear**: one argument, degree 1 everywhere, no constant part.
  `as_linear()` returns a plain `LinearOperator` built with the existing
  algebra (`*`, `+`, scaling) and `fix_left`/`fix_right` for bilinear nodes
  whose other input is a parameter, so `assemble()` and
  `pairing_adjoint()` keep working and `lie_derivative()` becomes a
  one-liner.
- **Affine**: linear plus a constant part, reported as such;
  `LinearProblem` can take it and move the constant to the right-hand side.
- **Bilinear**: two arguments, degree 1 in each. `as_bilinear()` returns a
  `BilinearOperator` whose `fix_left(a)` partially evaluates the graph
  (storing the intermediate forms that depend only on `a`).
- **Nonlinear**: anything else.

### B.4 Evaluation

- Common subexpressions are shared nodes and are evaluated once per apply.
- Each node owns one intermediate `Form`, allocated at `create()`, reused by
  every apply. A composed operator is therefore not safe to apply from two
  threads at once (documented; DecLib++ is MPI-parallel, not
  thread-parallel, at this level).
- Linear nodes use `apply_add` where possible so that `A(x) + B(y)` writes
  into one output without a temporary.
- Parameters are read by reference, like `fix_left` today: changing the
  parameter form changes the operator. `cache_key()` of every operator the
  composed operator hands out sums the `Form::state()` of its parameters
  (and of the linearization point, for Jacobians).

### B.5 `LieDerivative` and `derived.hpp`

`LieDerivative` is reimplemented as a thin wrapper over a
`ComposedOperator` (same public API, same results to round-off) and
`LieLinearization` is deleted. This is the first real user of the
framework and the regression test for it. `codifferential`,
`hodge_laplacian`, `mass` and `lie_derivative` stay as they are.

### B.6 Pointwise algebra and special functions

Chris asked (decision L.13) for pointwise operations as a public
capability: the usual algebra (addition, subtraction, multiplication,
division, powers) and the common special functions, usable on their own and
as nodes of composed operators (reaction terms, equations of state,
solution-dependent coefficients).

- **Which forms.** A pointwise value is only meaningful where a cochain
  value is a point value or a density: 0-forms (primal or dual, values at
  vertices) act on their values, and n-forms act on their densities
  `v / |cell|`, with the result multiplied back by `|cell|`. Both operands
  of a binary operation must have the same `FormType` (and, for n-forms, the
  same complex). Any other degree throws `TypeError` when the node is
  built. Vector-valued 0-forms act componentwise. Products between forms of
  different degrees stay with `Wedge`.
- **Operations.** On `Expr`s, `Form`s and scalars: `x + y`, `x - y`, `x * y`,
  `x / y`, `pow(x, p)` (real `p`, and `pow(x, y)`), `-x`, scalar-and-form
  mixes (`2.0 / x`, `x + 1`), and the functions `exp`, `log`, `sqrt`,
  `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`,
  `tanh`, `abs`, `min`, `max`. `abs`, `min` and `max` are not differentiable
  at their kinks and use a one-sided derivative there (documented).
  On a `Form`, `declib::pointwise::exp(f)` returns a new form; on an `Expr` it
  builds a node.
- **Class.** `PointwiseMap` is a `NonlinearOperator` (two-argument
  operations go through `ComposedOperator`) evaluated by one Kokkos kernel
  per node over the owned values; fusing a chain of pointwise nodes into one
  kernel is an optimisation for later. C++ users can also pass their own
  Kokkos-callable functor with its derivative,
  `PointwiseMap::create(space, f, df)`. Python gets the built-in operations
  (evaluated in C++); a Python callable is accepted too, evaluated on the
  host through NumPy, and documented as slow.
- **Derivatives.** The Jacobian of a unary node is the diagonal operator
  `diag(f'(x))` (for n-forms the density scaling cancels), exact and
  `is_diagonal()`, so it is its own transpose and assembles to a diagonal
  matrix; a binary node gives one diagonal block per argument. Pointwise
  nodes therefore always have exact Jacobians and adjoints.

## C. Jacobians and approximate Jacobians (item 1)

### C.1 Exact Jacobian by the chain rule

The Jacobian of a composed operator at `x` is formed symbolically from the
graph (forward mode). The derivative of each node with respect to argument
`j` is a `LinearOperator` from argument `j`'s space to the node's space:

- argument `j`: identity; other arguments and parameters: zero (null);
- `A(y)`: `A * Dy`;
- `B(a, b)`: `B.fix_right(b_val) * Da + B.fix_left(a_val) * Db`, where `a_val`,
  `b_val` are the node's intermediate forms at the linearization point;
- `F(y)`: `F.jacobian(y_val) * Dy`;
- sums and scalings: the same sums and scalings of the derivatives.

Block `(i, j)` of the result is the derivative of output `i` with respect
to argument `j`; blocks that are identically zero are null, so the
`MultiOperator` (section D) can skip them in `MATNEST`. The intermediate
values the Jacobian needs are evaluated once when the Jacobian is built and
refreshed when the state of the linearization point changes (the same
`Form::state()` test `LieLinearization` uses now). Because each block is an
ordinary `LinearOperator` built from the existing algebra, Jacobians are
available both as shells (matrix-free) and assembled.

### C.2 Approximate Jacobians

Every node carries a linearization rule, chosen when the node is built
(`Expr` methods) with a default from the operator:

```cpp
enum class Linearization {
    Exact,        // the true derivative (default where available)
    Approximate,  // the operator's cheaper linearization
    Frozen,       // derivative of this node dropped: its inputs treated as constants
};
```

- `NonlinearOperator` gains `virtual OpPtr approximate_jacobian(const Form& x)
  const` (default: `jacobian(x)`) and `virtual bool has_exact_jacobian()
  const` (default true). `LieDerivative` with WENO reports
  `has_exact_jacobian() == false`, and its Picard linearization is its
  approximate Jacobian; when the exact WENO Jacobian (already in `TODO.md`)
  is written, it becomes `jacobian()` and nothing else changes.
- Non-bilinear `BilinearOperator`s (WENO `InteriorProduct`) linearize with
  `linearization(X, alpha)` in the approximate mode; the bilinear
  `fix_left`/`fix_right` rule above is exact for bilinear ones.
- `Frozen` on a node removes that node's contribution to the Jacobian:
  for example freezing the advecting velocity in `wedge(q, hu)` gives the
  usual Picard (Oseen-type) linearization of a nonlinear advection term,
  and freezing a solution-dependent Hodge star coefficient gives a lagged
  coefficient.
- `ComposedOperator::jacobian(x, kind)` with `kind == Exact` uses each
  node's exact rule (and throws `TypeError` naming the node when one has
  none); with `kind == Approximate` it uses each node's own rule
  (`Approximate` or `Frozen` where set, `Exact` elsewhere).

Solvers use this pair as PETSc intends: the exact Jacobian as the operator
`Amat` (matrix-free when it is cheap to apply but expensive to assemble, or
the PETSc finite-difference `MatCreateSNESMF` when no exact Jacobian
exists), and the approximate, assembled Jacobian as the preconditioning
matrix `Pmat` (section F).

### C.3 Reassembly with a fixed sparsity pattern

Newton iterations reassemble the Jacobian every step with the same
sparsity. Today `Compose::assemble` calls `MatMatMult(..., MAT_INITIAL_MATRIX,
...)` each time, and `assemble()` always returns a new `Mat`. Add:

- `virtual void LinearOperator::assemble_into(Mat A) const` (done in step
  1): refill a matrix previously returned by `assemble()`, keeping the PETSc
  object. The default assembles anew and copies into `A`, letting `A` grow
  when the pattern changed (an upwind side that flipped).
- Still to do, when solvers show it matters: keep the symbolic phase of
  composite products (`MatProduct`, `MatProductNumeric` per call) and refill
  stencil operators with `MatSetValuesCOO`. This needs to know when a
  factor's sparsity pattern is fixed: the frozen upwind and WENO interior
  products drop zero weights, so their pattern follows the sign of `X`.
- Solvers call `assemble()` once and `assemble_into()` afterwards.

### C.4 Checks

`ComposedOperator::check_jacobian(x, dx)` (and the same function on
`NonlinearOperator`) returns the Taylor remainders
`|F(x + h dx) - F(x) - h J dx|` for a sequence of `h`, for the tests and for
users debugging their own nonlinear operators (PETSc's `-snes_test_jacobian`
works too, on assembled Jacobians).

### C.5 The capability contract

From Chris's review: every operator, composed or not, provides, where
relevant, the **action**, the **adjoint action**, **assembly**, **adjoint
assembly**, the **Jacobian** (assembled and as an action) and the
**Jacobian adjoint** (assembled and as an action). The adjoints are needed
for future work on differentiability (adjoint sensitivities, gradients
through solvers), so they get the same care as the forward operators.

"Adjoint" covers both adjoints DecLib++ already distinguishes: the
algebraic transpose `A^T` of the coefficient matrix (`apply_transpose`),
which reverse-mode differentiation needs, and the pairing adjoint
`A^dagger : W^* -> V^*` (`pairing_adjoint()`), the metric-free adjoint of
the DEC structure. The second is built from the first and the pairing
signs, so the contract is stated for `A^T` and `pairing_adjoint()` follows.

| Capability | `LinearOperator` A | `BilinearOperator` B at (a, b) | `NonlinearOperator` / `ComposedOperator` F at x | `MultiOperator` |
|---|---|---|---|---|
| Action | `apply` | `apply(a, b, c)` | `apply(x, y)` | `apply` |
| Adjoint action | `apply_transpose`, `pairing_adjoint()` | through its Jacobian | through its Jacobian | blockwise transposes |
| Assembly | `assemble` | n/a | n/a | `assemble` (nest or monolithic) |
| Adjoint assembly | `assemble_transpose` (new) | n/a | n/a | `assemble_transpose` |
| Jacobian action | A itself | `jacobian(a, b)` = `[fix_right(b), fix_left(a)]` (new, a 1 x 2 `MultiOperator`) | `jacobian(x)->apply`, `apply_jacobian(x, v, out)` (new) | itself |
| Jacobian assembled | `assemble` | `jacobian(a, b)->assemble()` | `jacobian(x)->assemble()` | itself |
| Jacobian adjoint action | `apply_transpose` | `jacobian(a, b)->apply_transpose` | `apply_jacobian_transpose(x, w, out)` (new) | itself |
| Jacobian adjoint assembled | `assemble_transpose` | `jacobian(a, b)->assemble_transpose()` | `jacobian(x)->assemble_transpose()` | itself |

Rules:

- **Matrix-free adjoints.** An adjoint action must not assemble when the
  forward action does not. Today the default `apply_transpose` multiplies by
  the transpose of the cached assembled matrix; that stays as the last
  resort only. Checked in the code on 2026-12-04: `ExteriorDerivative`,
  `HodgeStar`, `Trace`, `ProxyReconstruction`, the boundary operators,
  `BoundaryProjection`, `LieLinearization` and the algebra classes
  override `apply_transpose`. The frozen-argument operators do not:
  `FixedWedge` (cup product), `InFormOp` and `InVectorOp` (interior
  product, including its linearization) and the generic `FixedArgument`.
  They get transposed Kokkos kernels (the forward stencil weights applied as
  a scatter). `MATSHELL`s already forward `MatMultTranspose`.
- **`assemble_transpose(MatType)`** on `LinearOperator`: default
  `MatTranspose` of the matrix assembled in the target type (no
  `MatConvert`), with `assemble_into`-style reuse; COO-assembled operators
  can assemble the transpose directly by swapping row and column indices.
  `transpose(A)->assemble()` calls it.
- **Jacobian-vector and vector-Jacobian products.** `NonlinearOperator`
  gains `apply_jacobian(x, v, out)` (default `jacobian(x)->apply`) and
  `apply_jacobian_transpose(x, w, out)` (default
  `jacobian(x)->apply_transpose`), so a reverse-mode sweep does not have to
  build Jacobian objects. `ComposedOperator` implements the second as a
  reverse sweep over its graph: one forward pass that stores the
  intermediate values, then the transposes of the node Jacobians applied in
  reverse topological order, accumulating into the argument adjoints
  (shared nodes sum their contributions). Its assembled Jacobian adjoint is
  the transpose of the assembled Jacobian, blockwise for multi-form spaces
  (`(J^T)_{ji} = (J_{ij})^T`).
- **Approximate Jacobians** have adjoints too: the adjoint of the
  approximation, documented as such and never presented as the exact
  adjoint. WENO operators expose the adjoint of their Picard linearization
  until the exact WENO Jacobian exists.
- **Python** mirrors every entry of the table; a Python `NonlinearOperator`
  subclass may override `apply_jacobian_transpose`, otherwise it falls back
  to the transpose of its `jacobian()`.
- **One test for the contract.** `tests/operator_contract.hpp` (and
  `python/tests/operator_contract.py`) holds a generic checker run over
  every concrete operator, every derived operator, composed operators and
  multi-operators: action vs shell vs assembled; `<A v, w> = <v, A^T w>`
  (matrix-free and assembled); `assemble_transpose()` equals the transpose
  of `assemble()`; `<A x, beta> = <x, A^dagger beta>` in the pairing;
  Jacobian Taylor test; Jacobian action vs assembled; Jacobian adjoint
  action vs assembled; `apply_jacobian_transpose` equals
  `jacobian(x)->apply_transpose`. A new operator joins the list in the
  pull request that adds it (a rule added to `AGENTS.md`).

## D. `MultiFormSpace`, `MultiForm`, `MultiOperator` (item 2)

### D.1 `MultiFormSpace`

The product `V_0 x V_1 x ... x V_{m-1}` of form spaces, the DEC analogue of
a mixed function space.

```cpp
class MultiFormSpace {
public:
    static MultiSpacePtr create(std::vector<SpacePtr> components,
                                std::vector<std::string> names = {});
    std::size_t size() const noexcept;
    const SpacePtr& component(std::size_t i) const;
    const std::string& name(std::size_t i) const;   // default: "0", "1", ...
    MultiSpacePtr dual_space() const;               // componentwise
    MPI_Comm comm() const;
    IS global_is(std::size_t i) const;              // owned dofs of component i in the global vector
    IS essential_is() const;                        // union of component essential dofs, offset
};
```

- Components can be any mix of primal- and dual-hosted spaces, of any degree,
  on the same manifold (required at first: the components must share the
  communicator and partition; see L).
- A `FormSpace` converts implicitly to a one-component `MultiFormSpace`.
- **Layout**: one monolithic global vector of type `VECKOKKOS`, ordered rank
  by rank and, within a rank, component by component (the `DMComposite`
  ordering). The layout comes from a `DMComposite` of the components' `DM`s
  (`DMCompositeGetGlobalISs` gives the field index sets); the composite is
  never attached to a `KSP` or `SNES` with `KSPSetDM`, so PETSc never tries to
  build operators from it, and field splits are set from the index sets
  (section E.3).

### D.2 `MultiForm`

```cpp
class MultiForm {
public:
    explicit MultiForm(MultiSpacePtr space);
    static MultiForm view_of(MultiSpacePtr space, Vec v);   // for PETSc callbacks
    Form&       component(std::size_t i);        // a live view, writes go to the global vector
    const Form& component(std::size_t i) const;
    Form&       operator[](std::size_t i);
    Vec global_vec();                             // the monolithic vector
    MultiForm copy() const;
    // axpy, scale, norm, dot as on Form
};
```

- Components are persistent `Form` views into the monolithic vector: on
  each rank a component's owned values are contiguous, so a component `Vec`
  wraps that slice without copying (`VecCreateMPIKokkosWithArray` on the
  slice of the device array, or `VecGetSubVector` with a contiguous index
  set, whichever proves robust across PETSc 3.22 to the latest; see L).
  Each component keeps its own ghosted local vector, so ghost exchange and
  natural boundary data work per component exactly as for a `Form`.
- Because components are persistent `Form` objects, the boundary data a
  user sets on a component survives being handed to a solver (section G).

### D.3 `MultiOperator`

A block linear operator `V_0 x ... x V_{n-1} -> W_0 x ... x W_{m-1}`.

```cpp
class MultiOperator {
public:
    static MultiOpPtr create(std::vector<std::vector<OpPtr>> blocks,   // null = zero block
                             MultiSpacePtr domain = {}, MultiSpacePtr range = {});
    const OpPtr& block(std::size_t i, std::size_t j) const;
    void apply(const MultiForm& x, MultiForm& y) const;
    void apply_transpose(const MultiForm& y, MultiForm& x) const;
    MultiOpPtr pairing_adjoint() const;     // (A^dagger)_{ji} = (A_{ij})^dagger
    Mat shell() const;                      // MATSHELL on the monolithic layout
    Mat assemble(MatType type = MATNEST) const;
    void assemble_into(Mat A) const;
    bool is_identity() const noexcept;
    bool is_diagonal() const noexcept;      // block diagonal with diagonal blocks
};
// algebra: A * B (block products), A + B, a * A, transpose, identity(space),
// block_diag({A, B, ...}).
```

- Spaces are inferred from the blocks when not given; a row or column with
  only null blocks needs the space passed explicitly. Mismatched spaces throw
  `TypeError` at `create()`.
- **`assemble(MATNEST)`** (default) assembles each non-null block in
  `MATAIJKOKKOS` (the existing `assemble()`) and wraps them with
  `MatCreateNest`, using the field index sets of D.1. This is what
  `PCFIELDSPLIT` wants and costs nothing extra.
- **`assemble(MATAIJKOKKOS)`** builds one monolithic matrix, needed for
  direct solvers (`-pc_type lu` with MUMPS) and for algebraic multigrid on
  the whole system. Following the `AGENTS.md` rule (build in the target type,
  do not `MatConvert` an MPI matrix into a Kokkos type), it gathers each
  assembled block's local rows (`MatGetRow`), shifts the indices by the block
  offsets and assembles once with COO in the target type.
- A `ComposedOperator`'s Jacobian is a `MultiOperator` (section C.1); a
  one-by-one `MultiOperator` converts to its single `OpPtr`.
- Essential conditions on components: `apply_essential(MultiFormSpace,
  Mat, MultiForm&, MultiForm&)` zeroes rows and columns through the offset
  union of the component index sets (`MatZeroRowsColumns` on `MATNEST`
  where PETSc supports it, otherwise block by block: unit diagonal in the
  diagonal blocks, zero rows/columns in the off-diagonal ones).

## E. `LinearProblem`, `LinearSolver` (item 4)

### E.1 `LinearProblem`

The data of `A x = b`: what to solve, not how.

```cpp
class LinearProblem {
public:
    static std::shared_ptr<LinearProblem> create(OpPtr A, const Form& b);
    static std::shared_ptr<LinearProblem> create(MultiOpPtr A, const MultiForm& b);
    static std::shared_ptr<LinearProblem> create(ComposedPtr A, const MultiForm& b); // linear or affine
    // Explicit special case: x = b (the identity on the space).
    static std::shared_ptr<LinearProblem> identity(SpacePtr space);
    static std::shared_ptr<LinearProblem> identity(MultiSpacePtr space);

    MultiForm& rhs();                         // may be changed between solves
    void set_preconditioner(OpPtr / MultiOpPtr P);  // assembled for the PC; default: A itself
    void set_null_space(NullSpace ns);        // constants, or user forms
    void set_schur_preconditioner(OpPtr S);   // for fieldsplit Schur (E.3)
};
```

- Essential conditions come from the domain spaces (`with_essential()`),
  natural boundary data from the solution form (section G). An affine
  composed operator moves its constant part to the right-hand side.
- **Null spaces**: `NullSpace::constants(space)` (the kernel of the periodic
  or pure-natural Laplacian on 0-forms, and its dual analogue on n-forms),
  `NullSpace::from_forms({...})` for harmonic forms; attached with
  `MatSetNullSpace` (and `MatSetTransposeNullSpace` when the operator is not
  symmetric). This removes the `+ identity(V0)` shift the quickstart uses
  today.

### E.2 `LinearSolver`

```cpp
struct SolveResult { bool converged; int reason; PetscInt iterations; Real residual_norm; };

class LinearSolver {
public:
    explicit LinearSolver(MPI_Comm comm, LinearSolverOptions options = {});
    // options: prefix, rtol/atol/max_it, matrix_free (shell Amat + assembled Pmat),
    //          strategy (Auto, Krylov), throw_on_divergence = true
    KSP ksp();                                 // the underlying KSP, for anything else
    void set_problem(std::shared_ptr<LinearProblem> p);   // sets operators, splits, null space
    SolveResult solve(Form& x);                // uses the problem's current rhs
    SolveResult solve(MultiForm& x);
    SolveResult solve(const Form& b, Form& x); // one-off right-hand side
};
```

- One `KSP` per solver, configured from options (`KSPSetFromOptions` with
  the prefix), so everything PETSc offers (`-ksp_type`, `-pc_type`,
  monitors, `-ksp_view`) works.
- The matrix is assembled when the problem is set and refilled with
  `assemble_into()` when the operator's `cache_key()` changes (frozen
  arguments moved, a parameter changed); `KSPSetOperators` is called again
  then, so the preconditioner is rebuilt only when needed.
- `throw_on_divergence` (default true, matching `inverse()` today) throws
  `declib::Error` with the `KSPConvergedReason`; otherwise the result says
  what happened.
- `inverse(A, KSPOptions)` is reimplemented on `LinearSolver`, so there is
  one `KSP` code path; its public behaviour is unchanged.

### E.3 Block systems

When the problem is on a `MultiFormSpace`:

- the matrix is `MATNEST` by default (`-declib_mat_type aijkokkos`, or the
  option field, asks for the monolithic one);
- `PCFIELDSPLIT` is set up with `PCFieldSplitSetIS(pc, name, is)` for every
  component, using the names of the `MultiFormSpace`, so
  `-fieldsplit_u_pc_type`, `-pc_fieldsplit_type schur`, and so on, work by
  name;
- `set_schur_preconditioner(S)` installs `S` with
  `PCFieldSplitSetSchurPre(pc, PC_FIELDSPLIT_SCHUR_PRE_USER, S)`. With the
  diagonal Hodge star, the Schur complement of the mixed Hodge Laplacian
  (of the form `D M^{-1} D^T`, a product of incidence matrices and a
  diagonal) assembles *exactly* through the existing algebra, so fieldsplit Schur on mixed
  problems needs one outer iteration: a property worth a test and a
  paragraph in the docs.

### E.4 Identity and diagonal left-hand sides (explicit time stepping)

Explicit Runge–Kutta methods for `M u' = G(u)` need, per stage, one
evaluation of `G` and one solve with `M`. When `M` is the identity, or the
diagonal Hodge star / mass matrix (the lumped case the diagonal star gives
for free), that solve must cost no more than a copy or a pointwise
division.

- `LinearProblem::identity(space)` makes the problem `x = b`.
  `LinearSolver::solve` then copies `b` into `x` (no copy when they are the
  same form), sets the essential values on constrained dofs, creates no
  `KSP`, and reports zero iterations.
- With the default strategy `Auto`, the solver also takes this path when
  `A->is_identity()` (a new virtual on `LinearOperator`, true for
  `identity()` and for `a * identity()` with `a == 1`), and the pointwise path
  `x = b / diag(A)` when `A->is_diagonal()`, exactly as `inverse()` does now
  for diagonal operators. For `MultiOperator`s: block identity / block
  diagonal with diagonal blocks. `strategy = Krylov` forces a `KSP`.
- An example (section J) shows an SSP-RK3 step of WENO advection with
  `LinearProblem::identity` and with the diagonal mass matrix, and the test
  suite checks that no `KSP` is created and that mass is conserved to
  round-off.
- Time integration itself lives in user libraries (decision L.11);
  DecLib++ does not wrap PETSc `TS`. The problems give such libraries what
  they need: the identity/diagonal fast path for explicit stages and the
  `sigma`/`tau` coefficients of F.1 for implicit ones (the same shift a
  `TS` IJacobian uses, so a user's own `TS` adapter stays thin).

## F. `NonlinearProblem`, `NonlinearSolver` (item 3)

### F.1 `NonlinearProblem`

The residual equation

    R(x) = sigma S x + tau F(x) - b = 0

where `F` is a `ComposedOperator` (or a `NonlinearOperator`, wrapped), `S`
is the identity by default or any linear operator (a mass matrix, for
implicit Runge–Kutta stages of `M u' = G(u)`), and `sigma`, `tau`, `b`
change between solves. This is the existing `SnesResidual` design
generalized to multi-form spaces and to a shift operator.

```cpp
class NonlinearProblem {
public:
    static std::shared_ptr<NonlinearProblem> create(ComposedPtr F, const MultiForm& b);
    static std::shared_ptr<NonlinearProblem> create(NonlinearPtr F, const Form& b);
    MultiForm& rhs();
    void set_coefficients(Scalar sigma, Scalar tau);
    void set_shift_operator(OpPtr / MultiOpPtr S);  // default: identity
    void set_jacobian(JacobianMode mode);
    void set_preconditioner(...);                   // explicit Pmat, overrides the mode's choice
    void set_null_space(NullSpace ns);
    void residual(const MultiForm& x, MultiForm& r) const;
    MultiOpPtr jacobian(const MultiForm& x, Linearization kind) const;
};

enum class JacobianMode {
    Auto,                 // default; see below
    Exact,                // Amat = Pmat = exact, assembled
    ExactMatrixFree,      // Amat = exact shell, Pmat = approximate assembled
    FiniteDifference,     // Amat = MatCreateSNESMF, Pmat = approximate assembled (JFNK)
    Approximate,          // Amat = Pmat = approximate assembled (Picard / quasi-Newton)
};
```

- `Auto`: `Exact` when every node has an exact Jacobian; otherwise
  `FiniteDifference` (Newton–Krylov with the approximate Jacobian as
  preconditioner), which keeps Newton's convergence for WENO advection
  without the exact WENO Jacobian.
- The Jacobians are built once per problem (they hold the linearization
  point by reference) and refilled with `assemble_into()` at each Newton
  step.

### F.2 `NonlinearSolver`

```cpp
struct NonlinearSolveResult {
    bool converged; int reason; PetscInt iterations; PetscInt linear_iterations;
    Real residual_norm;
};

class NonlinearSolver {
public:
    explicit NonlinearSolver(MPI_Comm comm, NonlinearSolverOptions options = {});
    // options: prefix, rtol/atol/stol/max_it, throw_on_divergence = true
    SNES snes();
    LinearSolver& linear_solver();   // the SNES's KSP, with the fieldsplit setup of E.3
    void set_problem(std::shared_ptr<NonlinearProblem> p);
    NonlinearSolveResult solve(MultiForm& x);   // x: initial guess in, solution out
    NonlinearSolveResult solve(Form& x);
};
```

- One `SNES` per solver with `SNESSetFunction` / `SNESSetJacobian`
  callbacks outside `namespace declib` (the `AGENTS.md` rule about
  `PetscCall`), context destroy callbacks written for the 3.23 change.
- All `SNES` options keep working (`-snes_type`, line searches,
  `-snes_lag_jacobian`, `-snes_mf_operator`, `-snes_test_jacobian`).
- `NonlinearOperator::attach` and `SnesResidual` are replaced by
  `NonlinearProblem` + `NonlinearSolver` (see L for whether to keep them as
  thin wrappers); the examples and tests that use them move over.

## G. Boundary conditions in problems

- **Essential conditions**: taken from the domain spaces. The solution gets
  the prescribed values before the solve. Linear problems eliminate rows and
  columns as `apply_essential` does (symmetry preserved). Nonlinear problems
  replace the residual on constrained dofs by `x_i - g_i` and the Jacobian
  rows by identity rows (`MatZeroRows` with unit diagonal after each
  assembly; shells wrap the same masking), so Newton keeps the values fixed.
- **Natural boundary data**: today it is lost when a residual is
  evaluated on a `Form::view_of` (inside `SnesResidual`). Shells and
  matrices keep holding the linear part, by convention. The problems keep
  the user's solution `MultiForm`, whose components carry the boundary data,
  and every residual callback first copies that ghost layer into the view
  forms it builds. This uses `Form::copy_boundary_values_from(const Form&
  other)` (added in step 1; ghost layer only,
  no owned values), used by `MultiForm::view_of` and by the problem
  callbacks. Linear problems solve for the homogeneous part with the
  matrix and move `A lift(g)` (`Form::boundary_lift()`) to the right-hand
  side, as the docs describe now, but automatically.
- A test solves a Poisson problem with nonzero natural data through both
  `LinearSolver` and `NonlinearSolver` and checks second-order convergence,
  which would fail today if the data were dropped.

## H. Python interface

Mirrors of every class, following the existing pattern (thin pybind11
handles in `python/src/core.cpp`, pure-Python classes in `python/declib/`):

```python
from declib import Expr, ComposedOperator, MultiFormSpace, MultiForm, MultiOperator
from declib.solvers import LinearProblem, LinearSolver, NonlinearProblem, NonlinearSolver

a = Expr.argument(Vk)
X = Expr.parameter(flux)
L = ComposedOperator([d(ik(X, a)) + ik1(X, d(a))], [a])

W = MultiFormSpace([V0, V1], names=["sigma", "u"])   # mixed Hodge Laplacian on 1-forms
A = MultiOperator([[-M0, d0.pairing_adjoint() @ M1], [M1 @ d0, None]])  # sketch
solver = LinearSolver(comm, prefix="mixed_")
solver.problem = LinearProblem(A, b)
result = solver.solve(x)          # x: MultiForm; x["u"] is a Form view
solver.ksp                        # petsc4py KSP
```

- Python subclasses of `NonlinearOperator` can be nodes of a composed
  operator (called back through pybind11; slower, documented).
- `MultiForm.vec` and `MultiForm[i].vec` are petsc4py vectors that share
  memory with the C++ objects, as `Form.vec` does now.
- New module `declib.solvers` (problems and solvers); `Expr`,
  `ComposedOperator` and the multi classes live in `declib.operators` and
  `declib.forms` and are re-exported from `declib`.

## I. Tests

All C++ tests on 1, 2 and 4 ranks, looping over dimensions, mappings,
orientations and periodic/bounded grids where meaningful, checking
identities rather than numbers where possible (`AGENTS.md`).

- **Composed operators** (`tests/test_composed.cpp`, `python/tests/test_composed.py`):
  apply equals the hand-written composition; structure classification for a
  table of expressions; `as_linear()` agrees with the `LinearOperator`
  algebra (apply, assemble, shell, pairing adjoint); `as_bilinear()`
  agrees with `fix_left`/`fix_right`; exact Jacobians pass the Taylor test
  (remainder `O(h^2)`) for wedge, centered/upwind interior products and a
  pointwise nonlinear node; the approximate Jacobian of WENO equals
  `linearization()`; the reimplemented `LieDerivative` matches the old
  results to round-off and `d L_X = L_X d` still holds; `assemble_into()`
  after a parameter change equals a fresh `assemble()`.
- **Pointwise algebra** (`tests/test_pointwise.cpp`): every operation and
  function against the scalar function applied to 0-form values and n-form
  densities; identities (`exp(log x) = x`, `sin^2 + cos^2 = 1`,
  `x * (1/x) = 1`) to round-off; Jacobians by the Taylor test; type errors
  for other degrees and mismatched types.
- **Capability contract** (C.5): the generic checker over every operator,
  including the new matrix-free transposes of the frozen wedge and interior
  product operators and the reverse sweep of composed operators.
- **Multi spaces** (`tests/test_multi.cpp`): component views share memory
  and write through; field index sets partition the global vector on every
  rank count; `MATNEST`, monolithic and shell agree; block pairing adjoint
  identity; essential conditions on one component of a mixed system.
- **Linear solvers** (`tests/test_solvers.cpp`): mixed Hodge Laplacian
  `[sigma; u]` agrees with the eliminated `hodge_laplacian` solve to solver
  tolerance and converges at second order; fieldsplit Schur with the exact
  Schur preconditioner converges in one outer iteration; periodic Poisson
  with a constant null space and no shift; identity and diagonal problems
  create no `KSP` and are exact; `inverse()` results unchanged.
- **Nonlinear solvers**: `-Delta u + u^3 = f` with Newton converges
  quadratically (ratio of successive residuals); implicit WENO advection
  with `Approximate` converges linearly and with `FiniteDifference`
  superlinearly; the energy-conserving implicit midpoint advection run
  through `NonlinearProblem` matches `examples/advection.cpp` to round-off;
  natural boundary data is honoured (section G).
- `docs/developer/testing.rst` describes the new files.

## J. Documentation and examples

- New user-guide page **`solvers.rst`** ("Linear and nonlinear problems"),
  in the `docs/index.rst` toctree: problems vs solvers, options prefixes,
  block systems and field splits, null spaces, boundary conditions, explicit
  time stepping with an identity or diagonal left-hand side, Jacobian modes,
  with C++ and Python examples.
- **`products.rst`** gains a "Composed operators" section (expressions,
  structure analysis, Jacobians, approximate and frozen linearizations,
  the capability table of C.5) and a "Pointwise operations" section; the
  Lie derivative section points to it.
- **`AGENTS.md`** gains the capability contract: a new operator provides
  every relevant entry of the C.5 table, with matrix-free adjoints, and
  joins the contract test.
- **`concepts.rst`** gains "Multi-form spaces" (the mixed-space analogue,
  with a figure of the monolithic layout and its field index sets, drawn in
  `make_figures.py`).
- `docs/developer/architecture.rst`, `README.md` status list and `TODO.md`
  updated in the pull request that adds each piece.
- Examples (run as tests): `examples/mixed_poisson.cpp` and `.py` (block
  system, fieldsplit Schur), `examples/nonlinear_poisson.py` (Newton),
  `examples/explicit_advection.py` (SSP-RK3 with `LinearProblem::identity`
  and WENO), and `examples/advection.cpp` moved to `NonlinearProblem`.
- `examples/quickstart.cpp` and `.py` use `LinearSolver` with a null space
  instead of `inverse(A + I)`.

## K. Order of work

Each item is a pull request on its own new branch from `main`, with its
docs, tests and Python mirror in the same pull request.

1. **Groundwork and the capability contract** (done): `LinearOperator::assemble_into`,
   `assemble_transpose`, `is_identity`; matrix-free transposes for the
   frozen wedge and interior product operators, and a matrix-free apply of
   the frozen-weight WENO linearization; `NonlinearOperator::approximate_jacobian`,
   `has_exact_jacobian`, `apply_jacobian`, `apply_jacobian_transpose`; the
   contract test over every existing operator; `Form::copy_boundary_values_from`.
   Moved to later items: `BilinearOperator::jacobian` (returns a
   `MultiOperator`, so it comes with item 4) and the `MatProduct` reuse of
   C.3.
2. **Pointwise algebra and special functions** (done): `PointwiseMap`
   (one argument, a `NonlinearOperator`), `PointwiseBinaryMap` (two
   arguments, with diagonal partial Jacobians, ready to be graph nodes in
   item 3), `declib::diagonal`, the `declib::pointwise` functions and the
   arithmetic operators on `Form`s (cochain `+`, `-` and scalar multiples for
   any degree, pointwise products, quotients and sums with scalars), with
   Python (`declib.pointwise`, `Form` operators, Python callables on the
   host). Not done here: fusing chains of pointwise nodes (with item 3).
3. **`Expr` and `ComposedOperator`** (done) with exact and approximate Jacobians,
   their adjoints (reverse sweep), pointwise nodes, single-space only
   (Jacobians as `OpPtr`), `LieDerivative` reimplemented. Done as planned,
   plus: several arguments with one `OpPtr` partial derivative each and one
   reverse sweep for all of them; `BilinearOperator::is_linear_in_left`,
   `is_linear_in_right`, `approximate_jacobian_left` and
   `approximate_jacobian_right` (the interior product's is its
   linearization); `NonlinearOperator::check_jacobian` (C.4); Python
   subclasses of `LinearOperator` and `NonlinearOperator` as nodes (called
   back from C++). Not done here: the outputs are a single form (multiple
   outputs come with `MultiForm`), and pointwise chains are not fused.
4. **`MultiFormSpace`, `MultiForm`, `MultiOperator`** (done) and
   `BilinearOperator::jacobian`, then multi-argument
   composed operators with `MultiOperator` Jacobians. Done as planned,
   plus: composed operators with several outputs (one graph evaluation,
   one forward and one reverse sweep for all blocks, `as_multi_linear`);
   `BilinearOperator::approximate_jacobian` (null blocks where the
   approximation drops a dependence); `block_diag` and `identity(W)`.
   Differences: `MultiFormSpace` computes the `DMComposite` ordering itself
   (per-rank offsets and strided index sets) instead of building a
   `DMComposite`; components are `Form` views over slices of the monolithic
   `VECKOKKOS` vector, kept consistent with it through PETSc object states;
   `MatZeroRowsColumns` is not supported on `MATNEST`, so `apply_essential`
   eliminates a nest block by block (a null diagonal block of a constrained
   component gets a unit diagonal on the constrained values). Not done: the
   implicit conversion of a `FormSpace` to a one-component `MultiFormSpace`
   (`MultiFormSpace::create({V})` builds one); in approximate Jacobians a
   block whose every path the approximation drops is present and acts as
   zero rather than null.
5. **`LinearProblem`, `LinearSolver`** (done): identity/diagonal fast path, block
   systems with fieldsplit, null spaces, `inverse()` moved onto it,
   quickstart and mixed Poisson examples, explicit advection example.
   Done as planned, plus: `LinearSolver::solve_transpose` (single forms),
   `SolveResult`, `set_essential_values`, a public `cache_key` that
   composite operators (sums, products, transposes, pairing adjoints) and
   `MultiOperator` forward from their operands, and Python operators
   solved matrix-free. Differences: single-form problems are 1x1 block
   problems inside; the right-hand side is lifted with the full operator
   (`apply_full`, which reads the solution form's boundary data, the
   essential values and the constant part of an affine composed operator)
   instead of a separate boundary lift; zero diagonal blocks of a
   `MATNEST` become explicit zero diagonals (PETSc's Schur complement
   otherwise falls back to host vectors); with essential conditions a
   changed operator is reassembled and eliminated rather than refilled in
   place; `inverse()` keeps `KSPOptions` and reports divergence as
   `inverse(name): LinearSolver: KSP diverged (...)`. Not done:
   `solve_transpose` ignores essential conditions and null spaces.
6. **`NonlinearProblem`, `NonlinearSolver`** (done): Jacobian modes, essential and
   natural conditions, `attach`/`SnesResidual` replaced, advection example
   moved, nonlinear Poisson example. Done as planned, plus:
   `NonlinearProblem::create` from a `LinearOperator` (a shifted linear
   step), `resolved_jacobian_mode()`, `version()`, and helpers shared with
   `LinearSolver` (assembly, elimination, masked shells, null spaces, field
   splits). Differences: `NonlinearOperator` and `LinearOperator` problems
   are wrapped in a one-argument `ComposedOperator`; `NonlinearSolver`
   exposes `ksp()` instead of a `LinearSolver&` (the `KSP` of the `SNES` is
   set up with the same field splits and null spaces); changing the
   coefficients, the shift operator or the mode rebuilds the Jacobian
   matrices at the next solve rather than refilling them; a preconditioner
   operator is a fixed linear operator (refilled when its `cache_key`
   changes), not one that follows the iterate; the Schur complement
   preconditioner of `LinearProblem` has no nonlinear counterpart yet.
7. **Follow-ups** of steps 1–6, added by Chris on 2026-12-05:
   - **Linear solver**: `LinearSolver::solve_transpose` with essential
     conditions and (transpose) null spaces; refill the eliminated matrix
     in place (`assemble_into` plus elimination) when the operator of a
     problem with essential conditions changes, instead of assembling a new
     one; nested field splits for systems of more than two components.
   - **Nonlinear solver**: a Schur complement preconditioner for nonlinear
     block systems (built from the Jacobian at the iterate); refill the
     Jacobian matrices in place when only the coefficients change; a
     preconditioner operator that follows the Newton iterate.
   - **Composed operators**: keep the symbolic phase of the products in
     assembled composed Jacobians (`MatProduct` reuse, C.3); evaluate
     independent branches of a graph without a temporary per node (each
     inner node owns one form now); in approximate Jacobians, make a block
     null when the approximation drops every path from its argument to its
     output (now it is present and acts as zero).
   - **Pointwise operations**: fuse chains of pointwise operations into one
     kernel (`ComposedOperator` now sees the chains), and cache the cell
     measures per space instead of recomputing them for every
     `PointwiseMap`.
   - **Multi-form spaces**: implicit conversion of a `FormSpace` to a
     one-component `MultiFormSpace` (D.1).

## L. Decisions (confirmed by Chris on 2026-12-04)

Chris accepted every proposed default in his review of the plan, and
widened two points (13, and the capability contract, 14).

1. **Expression syntax**: an explicit `Expr` graph with `Expr::argument` /
   `Expr::parameter` leaves and call syntax `A(x)`, `B(a, b)`, `F(x)`.
2. **`ComposedOperator` is its own class** over `MultiFormSpace`s, with
   `as_linear()` / `as_bilinear()` / `as_nonlinear()` views.
3. **Default Jacobian** `JacobianMode::Auto`: exact and assembled when every
   node has an exact Jacobian, otherwise Jacobian-free Newton–Krylov
   preconditioned with the assembled approximate Jacobian.
4. **`MultiForm` storage**: one monolithic `VECKOKKOS` vector
   (`DMComposite` ordering), components as zero-copy views.
5. **`MultiOperator::assemble` default**: `MATNEST`; monolithic
   `MATAIJKOKKOS` on request.
6. **Same manifold**: all components of a `MultiFormSpace` share one
   `DiscreteManifold`.
7. **Identity/diagonal fast path**: both `LinearProblem::identity()` and
   automatic detection (`strategy = Auto`), with `strategy = Krylov` to force
   a `KSP`.
8. **Divergence**: solvers throw by default, with an option to return the
   result instead.
9. **`NonlinearOperator::attach` and `SnesResidual` are removed**; their
   users move to `NonlinearProblem` / `NonlinearSolver`.
10. **`inverse()`** keeps its API and is reimplemented on `LinearSolver`.
11. **Time integration** is done separately, in user libraries; DecLib++
    does not wrap `TS`.
12. **Field names**: optional names on `MultiFormSpace` fields, used for the
    fieldsplit prefixes; default `"0"`, `"1"`, ...
13. **Pointwise operations are public**, with the usual algebra
    (addition, subtraction, multiplication, division, powers) and common
    special functions (trigonometric, exponential, and so on); see B.6.
14. **Capability contract**: every operator, including composed ones,
    provides where relevant the action, adjoint action, assembly, adjoint
    assembly, Jacobian (assembled and action) and Jacobian adjoint
    (assembled and action); the adjoints are needed for future
    differentiability work. See C.5.
