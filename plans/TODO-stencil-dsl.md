# Plan: a stencil language and kernel compiler for composed operators

This file is a plan, not documentation. It designs a domain-specific
language for structured-grid stencil computations in DecLib++ and the
compiler under it: expression graphs of forms and operators are lowered to
an intermediate representation of stencils, transformed (fusion, removal of
temporaries, hoisting, tiling, differentiation), and turned into kernels for
the device the library runs on. It says what exists, what a measurement of
today's cost shows, what related systems do and what to take from each, the
design, the order of work, and the open questions (section N, each with a
suggested default). Nothing is implemented yet except the baseline
measurement in `tools/studies/stencil-dsl/`. This file is kept when the
work is done (Chris, 2026-12-13): it stays in `plans/`, marked finished at
the top, as the record of the design and its decisions; the docs describe
what was built, and work still left moves to `TODO.md`.

Scope, as requested: a language in the spirit of UFL and TSFC, compiled
into an intermediate representation of loop nests and from there into
kernels for a specific device, which automates loop fusion, tiling and the
elimination of temporaries for `ComposedOperator`s, and which gives
derivatives and adjoints of what it compiles (tangent, adjoint and
second-order kernels, the pieces of PDE-constrained optimization). Devito
and Bricks are related efforts; XLA and MLIR are to be assessed as parts of
the toolchain. A separate plan (`plans/TODO-differentiable-operators.md`,
pull request #98) covers differentiation of operators and composed operators at
the level of the expression graph and its use in time stepping; section H
states the interface between the two.

Steps run one at a time on Chris's go.

Contents

- A. The problem, measured
- B. What exists now
- C. Related systems and what to take from each
- D. The design in one picture
- E. The stencil representation
- F. Lowering the operators
- G. Transformations
- H. Derivatives and adjoints
- I. Backends: generated Kokkos code, MLIR, XLA
- J. Interfaces
- K. Tests
- L. Documentation
- M. Order of work
- N. Open questions, with suggested defaults

---

## A. The problem, measured

A `ComposedOperator` evaluates its graph node by node: one kernel, one
intermediate form, one local-to-global copy and one ghost exchange per
node. Only chains of built-in pointwise operations are fused (section B).

`tools/studies/stencil-dsl/` measures this on two small operators and a
Jacobian action (`FINDINGS.md` there has the tables; one core / four cores
of a 2.1 GHz Xeon, OpenMP backend, 128³ cells):

| | kernels | `⋆⁻¹d⋆d u + u³` | `⋆⁻¹d⋆((1+u²) ∧ du)` | tangent of the first |
|---|---|---|---|---|
| composed operator today | 9 to 14 | 580 / 233 ms | 988 / 340 ms | 554 / 250 ms |
| one hand-written kernel in the library's style | 1 | 206 / 62 ms | 239 / 76 ms | 178 / 88 ms |
| the kernel a code generator would emit | 1 | 15 / 7.9 ms | 16 / 7.1 ms | 16 / 6.5 ms |
| ratio of the first row to the last | | 38× / 30× | 61× / 48× | 36× / 38× |

Three conclusions shape the design:

1. **Fusion alone is worth 3 to 6×, specialization another 8 to 15×.**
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
   kernel is 36 to 38× faster than the forward sweep over the graph. (The
   reverse sweep is already 3 to 5× faster than the forward one, because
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
`Compose::apply` allocates on every application (question N.14).

Downstream, GEMINA-DEC does not use expression graphs yet: its brackets
apply DecLib++ operators one after another with their own temporaries
(`src/brackets/lie_poisson.cpp`). It is a C++ program configured from YAML
at run time, so the operators to compile are known only then. Both facts
matter below (questions N.2, N.4 and N.19).

## B. What exists now

- **The form language.** `Expr` (`include/declib/operators/composed.hpp`)
  is a typed, immutable DAG: arguments, parameters (forms by reference)
  and constants as leaves; `LinearOperator`, `BilinearOperator` and
  `NonlinearOperator` applications, linear combinations and pointwise
  operations as inner nodes. Spaces are checked when a node is built.
  `ComposedOperator::create(outputs, arguments)` takes one or several
  outputs that may share nodes, finds the structure (linear, affine,
  bilinear, nonlinear), and provides the capability contract: action,
  Jacobian by a forward sweep, Jacobian transpose by a reverse sweep,
  assembly from the operator algebra. `Expr::linearized()` attaches a
  `Linearization` rule (exact, approximate, frozen) to a node.
- **Fused pointwise chains.** The `Fuser` in `src/operators/composed.cpp`
  replaces chains of built-in pointwise operations and linear combinations
  on 0-forms and n-forms by one `Fused` node: a `FusedKernel` runs a tape
  of at most 48 instructions over 16 registers and 8 leaves, interpreted
  per point, with forward-mode derivatives in the same functor. It has no
  offsets: a stencil ends a chain.
- **Pooled temporaries.** `Workspace` gives nodes whose values do not
  overlap in time the same form (liveness from the last use); the
  linearization pins the inputs that local derivatives read.
- **Kernels.** The device kernels are few: `StencilOp` (d and the diagonal
  star, `src/stag/stencil.cpp`), the banded high-order star
  (`hodge_high_order.cpp`), `CupKernel` (`cup.cpp`), `InteriorKernel`
  (`interior.cpp`, the extrusion with its reconstructions, limiters and
  linearizations, about 4000 lines) and the pointwise kernels. Each is a
  generic functor configured by data. Everything else (Galerkin, MGD,
  discrete geometric, metric-averaged and collocation stars, boundary
  stars) is assembled on the host and applied as a sparse matrix, and
  inverse stars are Krylov or tensor-product solves.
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
  Essential conditions are constrained dofs handled by the solvers and
  `boundary_projection`.
- **Transposes.** The contract asks for matrix-free transposes written as
  scatters with atomics and `DMLocalToGlobal(ADD_VALUES)` (`AGENTS.md`).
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
| xDSL and the MLIR `stencil` dialect (Open Earth Compiler; Bisbas et al., ASPLOS 2024) | A stencil dialect (`stencil.apply` over values with relative `stencil.access`, fields and temporaries with bounds), a decomposition dialect and an MPI dialect, shared by Devito, PSyclone and Flang front ends, lowered through MLIR to CPUs, CUDA GPUs and FPGAs | The shape of the representation: statements with relative accesses and bounds carried by the values. An exporter to this dialect makes MLIR an experiment instead of a dependency (section I.3) | Lives in xDSL (Python), not upstream MLIR; bounds fixed at compile time; no boundary conditions; its own memory and MPI; GPU through the MLIR `gpu` dialect, not Kokkos |
| LAPIS (Sandia) | An MLIR compiler from linalg-on-tensors (PyTorch front ends) through a Kokkos dialect to Kokkos C++ source, ahead of time or compiled and loaded at run time | Confirms the target: emit Kokkos C++ source and compile it with the application's toolchain | Tensor and sparse linear algebra programs; nothing published on stencils, MPI or differentiation; brings LLVM as a dependency |
| XLA, JAX, StableHLO | A tensor compiler with fused element-wise kernels and automatic differentiation | An independent oracle for derivatives (section I.4) | Owns its buffers, specializes on array shapes (every rank has its own), CUDA first, a CPU backend not aimed at threaded stencil loops, no Kokkos or PETSc interoperation without workarounds (the JAX–PETSc hybrid JetSCI reports set-up and transfers dominating) |
| Enzyme, Clad | Differentiation of LLVM IR or C++ source; Clad differentiates Kokkos `parallel_for` in reverse mode with atomics | Not needed: the stencil representation is differentiated symbolically, which also gives gather-form adjoints | Reverse mode of generated loops would return scatters |

The domain here is narrower than any of these: fixed-offset stencils on
the strata of a `DMStag`, with the staggering, orientations, walls and
boundary data that DecLib++ already defines. A purpose-made compiler for
it is small (a scalar DAG with differentiation, a lowering per operator, a
few passes, one emitter) and keeps signs, layouts and boundary semantics
in one place.

## D. The design in one picture

```
Expr graph: forms, d, ⋆, ∧, i_X, pointwise            the form language (exists)
   │  lower: every operator writes its rows             section F
   ▼
stencil program: fields on strata, accesses with        section E
offsets, regions, a scalar expression DAG
   │  differentiate: tangent, adjoint, second order     section H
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
  users write exterior calculus, types are checked, graphs are shared. It
  stays the interface for composed operators, with small additions
  (options, `explain()`).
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
parameters), accesses, arithmetic, the functions of `PointwiseFunction`
and `PointwiseBinary`, integer powers, comparisons and `select`, table
lookups (`table[axis](i_a + o)`, and small tables indexed by a computed
wall class), and `stop_gradient` (section H.4). Sums over axes,
candidates and stencil points are unrolled when the operator is lowered;
bounded loops over large tables (the 729-point boxes of the block
reconstructions) are a loop node added when those are lowered.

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
outputs. Every level prints to a stable text form; that dump is the
exchange format for external tools (section I.3).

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
| `HodgeScheme::HighOrder` (`Pam`, `Full`, `Sbp`) applied forwards | Linear rows with per-axis coefficient tables and wall closures by distance class; the Krylov inverse stays opaque |
| Pointwise maps, pointwise binaries, linear combinations, `Fused` | The scalar DAG directly; replaces the `FusedKernel` tape inside compiled groups |
| `Wedge` with `CupProduct` and `AdjointCup`, `FiberProduct` | Bilinear rows; the `active` masks become regions; trace values become rows on extended cells |
| `boundary_projection`, essential masks | The identity on a region, zero elsewhere |
| `InteriorProduct` with `ExtrusionScheme` on pencils (centered, upwind, WENO and TENO families, velocity orders 2 to 6, the product corrections, face bounds, mixing ratios), `InteriorProductAdjoint`, `LieDerivative`, `SkewLieDerivative` | Nonlinear rows: the upwind switch is a `select`, the reconstruction weights are shared subexpressions and the first candidates for buffering (section G.2), irregular wall layouts are tables, the epsilon scale is a reduction. The largest piece of work (step 5) |
| Block and directional reconstructions | Opaque until the loop node of E.3 exists |
| Galerkin, MGD, discrete geometric, metric-averaged, collocation and boundary stars | Opaque (assembled matrices). The matrix-free MGD kernels planned in `plans/TODO-mgd-hodge-star.md` (step 4b) and the factored collocation kernels should be written in the stencil language when they are built, so they fuse |
| `inverse()`, `LinearSolver`, `Trace` and boundary-space operators, `ProxyReconstruction`, Python callback operators | Opaque |

Lowered operators keep their existing kernels: the node-by-node path stays
the reference (section K) and the fallback.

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
update written as one multi-output graph is fused like any other), data
layouts other than `DMStag`'s (the representation allows them; N.15),
overlapping communication with computation, and sequential sweep loops
(noted in C for later).

## H. Derivatives and adjoints

### H.1 Division of labour

The differentiable-operators plan transforms **graphs**: the tangent and
the adjoint of a composed operator are composed operators, with respect
to arguments or parameters, and second order is the tangent of the
adjoint. It owns what is not a stencil: Krylov inverses (transpose solves),
assembled operators, time stepping, checkpointing. This plan
differentiates **statements**: the representation provides
`tangent(statements, wrt)` and `adjoint(statements, wrt)`, so that every
lowered operator has its derivative rows without hand-written kernels,
and a derivative graph is lowered, fused and compiled like any other
graph. Covectors are Euclidean coefficient vectors, as in
`apply_jacobian_transpose` today.

### H.2 Tangents

For `y(p) = f(x_1(p + o_1), ..., x_m(p + o_m))` the tangent statement is

```
ydot(p) = sum_t  d_t f(...) * xdot_t(p + o_t)
```

with the partial derivatives formed symbolically in the scalar DAG and
shared with the value. A Jacobian action is then one kernel that reads the
linearization point and the direction (the tangent column of the table in
A). Derivatives of `abs`, `min`, `max`, `select` and comparisons follow
the conventions the pointwise operations have now (the derivative of the
selected branch).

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
is split (G.3) or the scatter form with atomics is emitted. Reads across
walls are data, not unknowns, and drop out of the adjoint: matrices and
transposes hold the linear part, as now. With gather-form adjoints the
transposed kernels that `AGENTS.md` asks every operator to write by hand
come from the forward definition.

### H.4 Linearization rules

`Linearization::Frozen` and `Approximate` become `stop_gradient` inside
the scalar DAG. The Picard linearization of a WENO interior product is
its statement with the nonlinear weights and the upwind switch behind
`stop_gradient`; the exact derivative is the same statement without it.
The exact WENO and TENO Jacobians (a `TODO.md` item) come from lowering
the extrusion, and the "frozen extrusion" primitive that the
differentiable-operators plan needs before then is the same statement
with the frozen parts passed as separate inputs.

### H.5 Second order

Tangent and adjoint compose: the tangent of an adjoint statement is a
statement. Hessian-vector products of a group are compiled as one kernel
group that shares the first-order subexpressions. Derivatives of the
scalar DAG exist to any order; the pointwise functions need their second
derivatives added to the tables.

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
products with refilled slots for the nodes inside a group; products
remain only across opaque nodes.

## I. Backends: generated Kokkos code, MLIR, XLA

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

### I.3 MLIR

Three places where MLIR could sit, and the assessment:

- **As the stencil representation** (the xDSL `stencil` dialect). Its
  concepts match section E, but it is a Python framework with compile-time
  bounds, no boundary conditions, and its own memory and MPI; adopting it
  moves the core of the compiler out of the library.
- **As the loop optimizer** (upstream `affine` and `scf` passes). Fusion
  and tiling of rectangular nests with constant offsets do not need
  polyhedral machinery; the decisions that matter here are the schedule
  of G.2 and the wall semantics of G.3, which MLIR does not know.
- **As the code generator** (LLVM, the `gpu` dialect, or LAPIS back to
  Kokkos source). Direct LLVM loses Kokkos, and with it HIP, SYCL and the
  `VECKOKKOS` interoperation; LAPIS emits Kokkos source, which the direct
  emitter of I.1 already does without an LLVM dependency.

So MLIR is not on the critical path. The design keeps the door open
cheaply: the printed program of E.6 maps one to one onto the `stencil`
dialect (`stencil.apply` with relative accesses, fields and temporaries
with bounds, stores over ranges), and step 8 writes that exporter and
compares the xDSL/MLIR pipeline with the generated Kokkos kernels on a
CPU and a CUDA device for the benchmark operators. The comparison decides
whether an MLIR backend is worth maintaining.

### I.4 XLA

XLA is not a fit for the production path: it owns its buffers and has
functional semantics while the data here are PETSc vectors on Kokkos
memory; it specializes on shapes while every rank has its own; its CPU
backend is not built for threaded stencil loops; and it has no route to
the HIP and SYCL devices Kokkos covers. What it offers cheaply is an
independent check: an exporter of the scalar DAG and statements to JAX
gives values, JVPs, VJPs and Hessian-vector products from a different
implementation of differentiation, to test H against on small grids
(step 8, optional).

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
- `apply_jacobian`, `apply_jacobian_transpose` and Jacobian assembly of a
  compiled operator use the kernels of H; the public interface does not
  change.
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
- **Derivatives**: Taylor remainders for tangents and second order, dot
  product tests for adjoints, assembled against matrix-free.
- **The representation by itself**: a host evaluator of statements, used
  to test each operator's lowering without the emitter, and the printed
  programs of a few graphs as golden files.
- **Discrete identities through compiled kernels**: `d d = 0`,
  conservation of n-forms under the Lie derivative, the Leibniz rule of
  the cup product.
- **Kernel provenance**: every test of compiled operators asserts that it
  did not fall back silently.
- `benchmarks/`: the baseline program becomes a benchmark of composed
  operators (node-by-node against compiled, with kernel counts), in the
  performance page of the docs.

## L. Documentation

A user-guide page on composed operators and compilation (options,
`explain()`, the cache, ahead-of-time builds, what is and is not lowered,
measured speedups), a developer page on the representation and on writing
`lower()` for a new operator (which then replaces the hand-written
transposed kernel in the contract section of `AGENTS.md`), the stencil
language page with `StencilOperator`, Doxygen and docstrings as the
conventions require, `README.md` status and `TODO.md` as steps land.

## M. Order of work

Each step is its own pull request, on Chris's go.

1. **The representation and the first lowerings.** Fields, accesses, the
   scalar DAG, statements, regions, programs and their printed form;
   `lower()` for d, the diagonal star, pointwise operations and linear
   combinations; the host evaluator; equivalence tests of the lowered
   programs against the operators, walls and natural data included. No
   code generation.
2. **Generated kernels.** The Kokkos emitter, compilation at run time, the
   cache, the ahead-of-time path, `ComposedOptions` and `explain()`;
   grouping, full inlining within the halo, splitting when it runs out,
   hoisting with coefficient structure, row loops. The benchmark of A as
   the acceptance test: the two operators there within a factor of 1.5 of
   the hand-written generated-style kernels.
3. **Derivatives.** Tangent and gather-form adjoint statements, compiled
   Jacobian actions and transposes behind the existing interface, device
   assembly from the pattern, `stop_gradient` for the linearization rules,
   second order. Coordinated with the differentiable-operators plan.
4. **Products, walls and high-order stars.** The cup products with their
   masks and trace rows, fiber products, `boundary_projection`, the
   high-order star with its closures; region splitting.
5. **The extrusion.** The interior product on pencils with every
   reconstruction family, limiters and mixing ratios, its adjoint, the Lie
   derivatives, the epsilon reduction; exact WENO and TENO derivatives.
6. **Scheduling.** The cost model, rolling buffers, blocking, tiling
   across kernels, user overrides.
7. **The stencil language for users.** `StencilOperator` in C++ and
   Python.
8. **Backend studies.** The exporter to the xDSL `stencil` dialect and
   the comparison of I.3; optionally the JAX oracle of I.4; GPU
   measurements of the generated kernels when a device build exists
   (`TODO.md`, "GPU verification"). Records the decisions, marks this
   file finished at the top and keeps it in `plans/`.

Steps 1 to 3 give compiled values and derivatives for graphs of d, ⋆ and
pointwise operations (Hodge Laplacians, wave and diffusion operators,
their Newton and adjoint solves). Step 5 is what the transport-dominated
models need; it can move ahead of step 4 (N.19).

## N. Open questions, with suggested defaults

1. **One language or two.** Keep `Expr` as the form language and add the
   stencil language below it, used by operators and later by users; or a
   new stand-alone language for everything? *Default: two levels, `Expr`
   stays.*
2. **Where the compiler lives.** C++ inside the library (lowering next to
   the operators, no Python needed by C++ applications such as
   GEMINA-DEC, printed programs for outside tools), or Python (faster to
   write, SymPy, loopy and xDSL at hand, Python needed whenever a kernel
   is generated)? *Default: C++ in the library.*
3. **What is generated.** Kokkos C++ source for every backend, or plain
   loops with OpenMP pragmas on hosts (faster to compile) and Kokkos only
   on devices? *Default: Kokkos everywhere, a precompiled header to keep
   compilation short, compile times measured in step 2.*
4. **Run time or ahead of time.** Both, in the lookup order of I.1, with
   compilation at run time on by default and the node-by-node fallback?
   Which matters more on the machines you target: are compilers available
   on their compute nodes? *Default: both; run-time compilation on; the
   ahead-of-time tool in step 2.*
5. **Fallback.** Keep the node-by-node evaluation as the reference and the
   fallback, with no device interpreter of the new representation?
   *Default: yes.*
6. **When compiled evaluation becomes the default.** Opt in first
   (`ComposedOptions`, the PETSc option), default per operator kind once
   its equivalence tests pass? *Default: yes; the switch of the global
   default is a decision at the end of step 5.*
7. **Equivalence standard.** Compiled results agree with node-by-node
   results to round-off, not bit for bit (inlining and sharing change the
   order of operations); no reassociation, fast-math or contraction
   beyond the compiler's defaults. *Default: as written, with a relative
   tolerance of 1e-12 in the tests.*
8. **Adjoint form.** Gather-form adjoints by default, scatter with atomics
   as the fallback, and `AGENTS.md` changed to say that operators with
   `lower()` do not write transposed kernels by hand? *Default: yes.*
9. **Interface with the differentiable-operators plan.** Graph
   transformations there, statement derivatives here (H.1)? *Default:
   yes; the differentiable-operators plan is being written to the same
   interface, to be confirmed when both are reviewed.*
10. **Exact derivatives of reconstructions.** Once the extrusion is
    lowered, the exact WENO and TENO Jacobians exist. Keep the Picard
    linearization as what `Linearization::Approximate` and the solvers'
    preconditioners use, with `Exact` available? *Default: yes.*
11. **Assembly from statements.** Replace `MatMatMult` chains inside a
    group by the device COO fill of H.7 in step 3? *Default: yes.*
12. **When the halo runs out.** Split the group and exchange the
    intermediate automatically, and report the width that avoids it; or
    throw and ask for a larger `stencil_width`? *Default: split and
    report.*
13. **Hoisted coefficients.** Trade memory for arithmetic by default, with
    constant and separable structure where the geometry has it and a
    budget option? *Default: yes.*
14. **The three changes that need no compiler** (end of A): do them now
    in a small separate pull request, since the node-by-node path stays
    as reference and fallback? *Default: yes.*
15. **Data layout.** Keep `DMStag` vectors as they are (interleaved
    strata), with a layout-independent representation; study blocked
    (Bricks-like) or per-stratum layouts only if step 2's profiles show
    the interleaving or the number of streams limiting? *Default: yes.*
16. **MLIR.** Off the critical path; the `stencil`-dialect exporter and
    the comparison in step 8 decide? LAPIS not adopted as the emitter?
    *Default: yes to both.*
17. **XLA.** Not in the production path; the JAX exporter as an optional
    derivative oracle in step 8, or dropped? *Default: optional, decided
    at step 8.*
18. **User-defined stencils.** `StencilOperator` in both C++ and Python in
    step 7, Python callbacks kept but opaque? *Default: yes.*
19. **Order.** Steps 4 and 5 as written (products and stars, then the
    extrusion), or the extrusion first because GEMINA-DEC's cost is in
    Lie derivatives and their adjoints? Which operators are the
    bottleneck in your runs now? *Default: as written unless your
    profiles say transport dominates.*
20. **Imperative code.** Fusion needs the graph. GEMINA-DEC applies
    operators imperatively; convert its brackets to `Expr` graphs (the
    differentiable-operators plan needs the same), or add delayed
    execution that records imperative `apply` calls and fuses them at the
    next read, as OPS does? *Default: graphs; no delayed execution.*
21. **Cache and parallel compilation.** Cache in
    `$DECLIB_KERNEL_CACHE` (default `~/.cache/declib/kernels`), keyed by
    the printed program and the build configuration; rank 0 compiles.
    *Default: as written.*
22. **Blocking and tiling.** Blocked row loops in 3D in step 2 (tile sizes
    as options), tiling across kernels in step 6, nothing in time?
    *Default: yes.*
23. **Assembled operators inside graphs.** Galerkin, MGD and collocation
    stars stay opaque; their planned matrix-free kernels are written in
    the stencil language when built. *Default: yes.*
24. **Second order.** Hessian-vector kernels in step 3 with the
    first-order ones, or later with the optimization work? *Default: in
    step 3.*
25. **Names.** `ComposedOptions`, `Evaluation::{PerNode, Compiled}`,
    `explain()`, `StencilOperator`, internal namespace `declib::ir`,
    sources in `src/ir/`? *Default: as written.*
