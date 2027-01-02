# Plan: the remaining pieces outside the generated kernels

This file is a plan, not documentation. It is kept when the work is done,
marked finished at the top; the docs describe what was built, and work still
left moves to `TODO.md`.

Asked by Chris on 2026-12-29: "make a plan for tackling the remaining DecLib
and gemina pieces. Can we inline the eos and face value calculations so that
they run on GPU?"

**Status: decided; steps 1, 5, 6 and 8 of section H are done.** Chris approved the plan on 2026-12-29 and took
the suggested answer to every question; section G records them. The order of
work is section H.

It continues `plans/TODO-stencil-dsl.md` (finished): every operator is written
as statements, from which `src/ir/` generates kernels for its action,
derivatives, transposes and matrices. Its audit left a list of pieces that are
still written by hand or that run on the host only. This plan says how each of
them goes, in DecLib++ and in GEMINA-DEC.

Not in this plan, since they have pull requests of their own: shared
divisions, an index of the kernel cache, boundary forms in the stencil
language, operators that run compiled but do not fuse, and the two slow cases
(transposed TRiSK derivatives at walls, `VelocityGradient` with walls). Chris
gave the go for those on 2026-12-29; section D builds on the boundary forms.

Contents

- A. What is left
- B. Point functions in generated code: the equation of state on a GPU
- C. Wall stencils from tables: block, directional and sector rules
- D. Closures and data at walls
- E. Hodge stars: Galerkin and collocation
- F. GEMINA-DEC's own loops
- G. Decisions
- H. Order of work

## A. What is left

DecLib++, from `cmake/host-loop-allowlist.txt` (category `kernel`), which a
test keeps exact:

| Piece | File | Lines | Runs | Section |
|---|---|---|---|---|
| Block, directional and sector stencils at walls | `src/stag/interior.cpp` | none left (42) | statements | C |
| Fluxes and traces through the walls of dual-hosted forms | `src/stag/interior.cpp` | none left (14) | statements | D |
| Penalties, inflow data and energy rate of `SkewLieDerivative` | `src/operators/skew.cpp` | none left (17) | statements | D |
| TRiSK wall and open-boundary closures | `src/stag/trisk.cpp`, `src/operators/trisk_closure.cpp`, `trisk_open.cpp`, `data_sites.cpp` | none left (25) | statements | D |
| Natural data of the Galerkin star and of its transpose | `src/stag/galerkin.cpp` | none left (4) | a matrix; in graphs statements | E |
| Matrix-free Galerkin mass matrix (opt-in) | `src/stag/galerkin.cpp`, `src/operators/hodge_star.cpp` | none left (6) | removed: slower than the matrix | E |
| Collocation star in 3D between walls | `src/stag/collocation.cpp` | none left (14) | products of matrices on hosts, the generated chain on devices | E |

Two more run through the generated kernels but on the host only, or cannot be
written by a user:

- **Point functions** (`PointFunction`, `Op::Call`): generated loops call a
  C++ function through a pointer. On a device a step with one has no kernel.
  On the host the call keeps the loop from vectorizing. (B)
- **Data parts in `StencilOperator`**: a user's stencil reads natural boundary
  data and cannot write them; the internal statements can. (D)

GEMINA-DEC has no hand-written loop in its models. It has:

| Piece | Where | Item there |
|---|---|---|
| 15 point nodes over the equation of state and the face values: cell thermodynamics, state weights, energy balance; Gibbs-Duhem face values and fluxes; weights and wave speed of the entropy dissipation; cell values, mobilities and wave speeds of the viscous regularization; its face targets, bounds and limiter | `src/functionals/compressible_euler.cpp`, `src/brackets/{lie_poisson,entropy_dissipation,viscous_regularization,viscous_target}.cpp` | P8 |
| Reductions per fiber component, masks and cell measures of the statistics | `src/discrete/form_measures.cpp` (4 lines) | P7 |
| Cell widths of mapped grids, values that depend on one axis | `src/discrete/dec_context.cpp` (3), `form_values.cpp` (1) | none yet |

The hand-written loops of both libraries over a whole grid were therefore the
block stencils at walls and GEMINA-DEC's set-up and statistics. Everything else on the lists touches boundary entries,
or is a matter of where a function's code lives.

## B. Point functions in generated code

### B.1 Yes, they can be inlined

What stands in the way is not the mathematics. All kernels of the table above
are already templates on the number type (`Real`, `Dual`, `HyperDual`),
header-only but for the equation of state, and need no allocation but for one
stack. Four things keep them on the host:

1. The generated loop sees a function pointer. It needs the text.
2. `EquationOfState` and `FluidHamiltonian` are called through virtual
   functions.
3. The adaptive quadrature of the Gibbs-Duhem face values keeps its panels in
   a `std::vector`.
4. They report a bad state by throwing.

### B.2 DecLib++: a point function that hands over its code

Built as step 1; the text below says what it became. The proposal had a list
of constants and a `fail(code)`; copying the object and returning a number did
the same with less.

```cpp
struct PointCode {
    std::vector<KernelHeader> headers; // the C++ text of the headers it needs, in order
    std::string type;                  // "gemina::kernels::CellThermodynamics<gemina::kernels::Nasg>"
    std::vector<std::byte> object;     // the bytes of an object of that type: its parameters
    bool iterates = false;             // loops until convergence: called in kernels for the host
};
class PointFunction { /* ... */ virtual const PointCode* code() const { return nullptr; } };
```

- The generated source holds each header once, copies the object before its
  loops and calls its template `operator()(const S* in, S* out)` where it called the pointer.
  A function without `code()` runs as before. `KernelFunction<K>` makes the
  whole `PointFunction`, host members included, from one such type.
- **The text, not a path to a header.** The key of a kernel is a hash of its
  source. If the source said `#include <gemina/...>`, a changed header would
  leave the key as it is and the cache would hand out the old kernel. It also
  lets an installed application compile kernels without its headers. CMake
  turns the kernel headers into a string at build time
  (`declib_embed_kernel_headers()`), and the library compiles the same
  headers, so there is one copy of the code.
- **The parameters are the object.** Its bytes come with the launch, as the
  run-time scalars do, so one kernel serves every parameter set. Tables are
  pointers in it: a `KernelTable` keeps the numbers in the memory of the host
  and of the device.
- **Derivatives.** `Op::Call` has five modes: value, `f'(x)v`, Jacobian,
  `f''(x)[v,w]` and Hessian. The kernel gets them from the dual numbers of
  `declib/kernel/dual.hpp` (`Dual`, `HyperDual`, taken over from GEMINA-DEC's
  `core/dual.hpp`) through `declib::kernel::call<mode>()`.
- **Errors.** The code returns the number of an error, 0 for none. A kernel
  for the host then calls the function at that point, which throws its
  message. A kernel for a device writes NaN there, and the first point that fails
  leaves its arguments; after the loop the host runs the function on them and
  throws its message, on every rank. The message is as good as before, and a
  kernel never throws.
- **Limits inside a kernel**: no allocation, no virtual call, no function of
  the standard library (the elementary functions are those of
  `declib/kernel/config.hpp`). The lint of B.4 finds what breaks them.

### B.3 GEMINA-DEC: the equation of state as a type

- `kernels/eos.hpp`: one plain struct per family (`Nasg`, which holds the
  ideal, stiffened and Noble-Abel gases, `VanDerWaals`, `Jwl`, `MieGruneisen`)
  with `point_values`, `intensive_state`, `helmholtz` and `response` as
  templates on the number type. The class `EquationOfState` keeps its
  interface and calls them, so configurations, initial conditions and checks
  do not change.
- The kernels become `CellThermodynamics<Eos>` and so on. `EquationOfState`
  names its type and hands over its bytes for `PointCode`. A type that a user adds
  without a kernel struct runs on the host as today.
- **The Mie-Grüneisen cold curve** is a table of Hermite cells: a
  `KernelTable`. The energy as an expression reads it through a chain of
  value-wise maps with functors of their own (`e_c`, `e_c'`, `e_c''`), which
  the generated loops do not contain: a step of its own, on a device too.
- **The inversion** (density from chemical potential and temperature) is a
  safeguarded Newton iteration of up to 200 steps, usually below ten. Loops
  with a data-dependent count run on a GPU; the slowest point of a warp
  decides. Its derivatives come from the implicit function theorem, as now,
  not from differentiating the iteration.
- **The adaptive quadrature** bisects depth first, to depth 20: at most 21
  panels wait at a time, so an array on the stack of the kernel replaces the
  vector (21 panels of 4 numbers and an integer, times 4 for `HyperDual`:
  under 3 kB).
- **Face values.** The Gibbs-Duhem kernel reads face means and jumps. Those
  are nodes before it, which fuse into the same loop once the call is code:
  one pass over the faces in place of three.

### B.4 How it is checked without a GPU

There is no GPU in the CI or in the containers. So:

- A build option runs the **device generator on the CPU**
  (`DECLIB_KERNEL_TARGET=device`, Kokkos with OpenMP): the same generated
  text, `MDRangePolicy` and `KOKKOS_FUNCTION` lambdas as for a GPU. It finds
  what the generator gets wrong for devices, and `explain()` lists steps
  without a device kernel. It does not find a header that calls a host
  function.
- A **lint** (`kernel-headers/<namespace>`) compiles every embedded header
  without the standard library, exceptions and run-time types: no allocation,
  no throw, no host function gets through.
- `clang -x cuda -fsyntax-only -nocudalib` checks host and device attributes
  without a GPU, where Clang is there.
- The run on a real GPU is on Chris's machine: a script builds both libraries,
  runs the test suites and `benchmarks/`, and prints one summary to send back.

### B.5 What to expect

On the host the calls cost little today (GEMINA-DEC's Euler steps are within 2
% of the hand-written loops), and inlined code vectorizes only where the
function has no iteration: the cell thermodynamics of the closed forms (NASG,
van der Waals, JWL), not the inversion. The gain is the GPU, where each of
these nodes copies its inputs to the host and back today. Compiling a kernel
with an equation of state in it takes longer; measure, and keep the call where
a host kernel gets no faster.

## C. Wall stencils from tables

A block, directional or sector rule reads a block of up to 9 cells per axis.
Next to walls and at cut cells each class of face (its distance to each wall,
3 to 7 per axis) has weights of its own, so one statement per class and cell
would give hundreds of thousands of terms. What the interior rows do already
(`Op::Dot`, a row of a matrix table times a pack of values) works here:

- **One statement with a class.** The weights of all classes go into one
  matrix table, row = class. The class of a point comes from one small table
  per axis. The statement is `dot(W, class(i, j, k), pack)`, with the pack
  clamped to the domain and zero weights where a class does not reach.
  `Op::Dot` needs a row that is an expression, today it is a constant.
- **Nonlinear rules** (WENO on blocks, sectors, multi-resolution) are those of
  the interior with such dots as candidates and quadratic forms as smoothness
  indicators.
- **Cut cells**: classes by the mask of the cut faces.
- **Derivatives and transposes** follow from the statement. The transpose
  gathers over the points whose block holds this one: their classes are the
  neighbours' (the loops by wall class of pull request #250 do the same for
  pencil rules).
- **Size**: a table of classes x cells x moments, 7³ x 9³ in the worst case, 2
  MB per component. It is built once per scheme and grid layout and shared.

Done when the 42 lines are gone, `Contract` passes with every kernel compiled,
and the wall loops take at most 1.2 times what the hand-written ones take.
Where a block rule at walls stays slower, the plan records by how much.

**Done, in another way than the tables above.** The least-squares fit of total
degree 2L on a block of (2L + 1)^n cells factors into polynomials orthonormal
along each axis, so the sums over a block go one axis after the other: those
along the axes other than the reconstruction's are temporaries on the cells
of the form, whose statements branch on the shift along one axis only, and the
last sum is in the face's flux. The cell that a fit matches exactly is a
correction of rank one. No table is larger than (2L + 1)^2 numbers per cell of
an axis, `Op::Dot` needs no row that is an expression, and the interior uses
the same statements, faster than before.

- Values against the hand-written kernels: equal to 3e-14 or better for the
  nine schemes in 1D to 3D (the 3D sector WENO5 excepted, which was not run),
  and in 1D and 2D with smooth switches, face bounds, mixing ratios, offset
  and ratio references and on curved grids.
- One application between walls (n-forms, one thread, new / by hand, ms):

  | Scheme | 2D, 12² | 3D, 9³ |
  |---|---|---|
  | WENO3 blocks | | 0.9 / 2.9 |
  | WENO5 blocks | 0.25 / 0.51 | 7 to 10 / 26 to 28 |
  | WENO3 directional | | 10 / 22 |
  | WENO3 sectors | | 12 / 36 |
  | WENO5 directional | 0.70 / 1.13 | 151 / 707 (11³) |
  | WENO5 sectors | 1.46 / 2.20 | not run |

  The first call compiles: 42 s to 217 s in 3D.
- Derivatives in the form on 64² cells between walls (one thread, on a busy
  machine, new / by hand, ms). The transposes keep their partials while the
  state stays the same:

  | Scheme | Derivative | Transpose, new state | Transpose, again |
  |---|---|---|---|
  | WENO3 blocks, weights held | 0.32 / 3.6 | 0.70 / 3.8 | 0.13 / 3.8 |
  | WENO3 blocks, Jacobian | 0.17 / 8.6 | 2.0 / 8.7 | 0.31 / 8.7 |
  | WENO5 blocks, weights held | 2.1 / 10 | 8.3 / 11 | 1.3 / 11 |
  | WENO5 blocks, Jacobian | 3.3 / 21 | 26 / 22 | 2.6 / 22 |

  The transposes store the covectors of the sums, and before them the
  derivatives in the coefficients and values of a face's candidates, which are
  temporaries too (in transposes only: evaluations are up to a third shorter
  and faster without). Without the first a new state took 55 and 94 ms for WENO5.
  Without the second the transpose of the frozen sector WENO5 with a limiter
  and a reference state stored 1,120 numbers per face and wrote 73 MB of
  source; now it writes 8. WENO5 on 3D blocks writes 11 MB for its frozen
  transpose, sectors in 3D 8 MB for one evaluation.
- The derivatives are those of the statements, so the limits that blocks had at
  walls are gone (the switch, a domain-mean epsilon, exterior values and
  reference states).
- Cut cells: block stencils refuse forms hosted on the dual complex of a grid
  with walls, so there are none.
- The hand-written kernel, its matrices and transposes are deleted (3,700
  lines), and the category `kernel` of the allowlist is empty.

## D. Closures and data at walls

All of these write or read values on the boundary. Once boundary spaces have
fields in the representation, each is a statement on a face stratum:

- **Traces and fluxes of dual-hosted forms** (14 lines, done): the value outside is
  a sum over the row next to the wall, the statement kind `Region::Outside`
  that natural data use.
- **`SkewLieDerivative`** (17 lines, done): penalties are `tau * (trace(u) - g)` on
  inflow faces, picked by the sign of the normal flux: a select. The energy
  rate is a reduction over the boundary.
- **TRiSK closures** (25 lines, done): `DataSite` lists the terms of each site by
  local index, and the closure functions, their graph nodes and the sums over
  the open faces all run the statements that these lists give: one per
  product of values, with its coefficients as a field. The derivatives come
  from the statements, so the lists are read at set-up only.
- **Writing data in the user's language** (done): `Stencil::write_data(axis,
  side, stratum, value)` gives the result of a `StencilOperator` natural data,
  in C++ and Python. Its test found that matrices left out what one node of a
  graph writes as data and the next one reads: also for the closures above. The
  generated assembly now reads such data from the statements that write them.

Done when `explain()` of GEMINA-DEC's curl form between walls shows no
node-by-node step but the solves.

## E. Hodge stars

- **Natural data of the Galerkin star** (4 lines, done): the wall columns are a
  sparse matrix from the boundary cells to the rows, applied with its
  transpose like the star's own matrix, on the device too. The cross pairings
  and the collocation mass star use the same one. In graphs these columns are
  reads of the statements (`MatrixStencil`), and their transposes come from
  there. (The plan was to write transposed statements for the star on its own
  as well: they would have needed the ghost layers of the widest row, which
  the matrix does not.)
- **Matrix-free Galerkin mass matrix** (6 lines, opt-in, removed): a sum over
  quadrature points or tensor factors, against the assembled matrix and the
  generated rows on 64³ between walls, one thread, ms per application
  (2026-12-29, a busy machine):
  Its loop stays for `WeightedMass` (6 lines with its operator), where the
  weight changes with every application, so that there is no matrix to keep.

  | Star | Matrix-free | Generated rows | Matrix |
  |---|---|---|---|
  | order 2, 1-forms, rectilinear | 152 | 17 to 22 | 12 |
  | order 2, 1-forms, mapped | 995 | 73 to 76 | 53 |
  | order 4, 3-forms, rectilinear | 288 | 35 to 37 | 56 |

  It was 8 to 14 times slower than the generated rows, so it is gone, with
  `HodgeOptions::matrix_free`. What it had for it: it builds several times
  faster at orders 4 and 6 and holds less memory. A star whose geometry
  changes every step would want that back, as a chain of one-dimensional
  steps.
- **Collocation star in 3D between walls** (14 lines, done): measured again with
  the loops by wall class, straight primal 1-forms, order 4, one thread, ms
  per application (2026-12-29, a busy machine):

  | Star | Matrices | Chain | Ratio |
  |---|---|---|---|
  | cross-paired, mapped, 32³ | 36 | 99 to 108 | 2.6 to 2.9 |
  | cross-paired, rectilinear, 64³ | 389 | 740 | 1.9 |
  | mass, mapped, 64³ | 116 | 266 | 2.3 |

  The loops by wall class do not close the gap. On 32³ the chain runs 52
  kernels of about 1 ms: 35 ms go to the interior boxes, 45 to the rows next
  to walls (their weights change from row to row and most are zero; the
  vectorized form is no faster), 20 to the values at the wall points; the
  kernel of the metric alone takes 30, as it sums over a square of points with
  9 x 9 weights near walls. A chain that interpolates axis by axis, with loops
  of their own for the faces, might reach about 1.3 times the matrices. So the
  matrices stay the choice on hosts in 3D between walls (`-declib_chains
  auto`), and the 14 lines, copies with signs between the points and the
  form, are matrices as well.

## F. GEMINA-DEC's own loops

- **P7, per-fiber statistics**: DecLib++ has reductions over a form
  (`Reduce::Sum`, `Max`, `Min`); what is missing is one per fiber component in
  one pass. A composed functional with several outputs does it (DecLib++),
  then `by_component` goes.
- **Masks, measures, widths**: `interior_mask`, `cell_measure`, `cell_widths`
  and `fill_along` depend on the coordinates of a cell. `StencilOperator`
  reads tables along an axis, which covers masks and axis values; the cell
  measure is a coefficient of the geometry. The width of a mapped cell needs
  the areas of its faces, which the geometry has.
- These run once at set-up or at output, so they matter for the audit and on a
  GPU (copies), not for speed.
- **P5, P6 and S15**: measurements from before the generated kernels became
  the default. Measure again and close or keep them.
- **The audit** (`cmake/check_host_loops.cmake`) covers `src/discrete/` too at
  the end, with an empty list.

## G. Decisions

All by Chris, 2026-12-29.

1. **The equation of state comes first (B)**, before the wall pieces (C, D).
   It answers a need GEMINA-DEC has today; C and D are a matter of
   completeness.
2. **A kernel holds the text of its point functions**, not a path to headers
   (B.2): the cache then notices a changed function, and installed
   applications compile kernels without their headers.
3. **CUDA is the first GPU target.** The generator writes Kokkos and does not
   depend on it; the script and the compiler checks of B.4 do.
4. **`Dual` and `HyperDual` move to DecLib++** as a public header,
   `declib/kernel/dual.hpp`.
5. **On the host, a function is inlined where it says it has no iteration.**
   Elsewhere the call stays. The measurement of B.5 can change this.
6. **The matrix-free Galerkin mass matrix is removed** if it is not faster than
   the generated rows on 64³ (E).
7. **The block rules at walls (C) come last.** They are the largest piece, and
   all of them run today.

## H. Order of work

Each step is one pull request per repository with tests, documentation and its
measurements in this file.

1. **DecLib++: point functions that hand over their code** (B.2, B.4): the
   interface, embedded headers, dual numbers, the error flag, the device
   generator on the CPU, the lint. Done when a test function with an
   iteration, a table and an error runs in every mode in both generators and
   gives the values, derivatives and messages of the call. **Done.**
2. **GEMINA-DEC: closed-form equations of state** (B.3): cell thermodynamics,
   state weights, energy balance, wave speeds, entropy dissipation and viscous
   regularization. Done when `explain()` of the Euler models names no call
   without code, results agree to round-off, and a step on the host is not
   slower than today.
3. **GEMINA-DEC: inversion and Gibbs-Duhem face values** (B.3), with the
   Mie-Grüneisen table. Done when all 15 point nodes have code. Closes P8 but
   for step 4.
4. **A run on a GPU** (B.4): the script, then what Chris's run finds.
5. **Boundary data and closures** (D), after the boundary forms:
   `SkewLieDerivative` and the dual-hosted traces, then the TRiSK closures,
   then the user's language. **Done.**
6. **Hodge stars** (E): the measurements first, then what they call for. **Done.**
7. **GEMINA-DEC: statistics and backend loops** (F), with the reductions per
   component in DecLib++.
8. **Block, directional and sector rules at walls** (C): one pull request, since
   the linear and the nonlinear rules share their sums and there are no cut
   cells. **Done.**
9. **The audit again**: the category `kernel` of the allowlist is empty, or
   each line left says why, and both libraries' tests run with every step
   compiled.
