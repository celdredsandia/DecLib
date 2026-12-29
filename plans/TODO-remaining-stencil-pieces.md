# Plan: the remaining pieces outside the generated kernels

This file is a plan, not documentation. It is kept when the work is done,
marked finished at the top; the docs describe what was built, and work still
left moves to `TODO.md`.

Asked by Chris on 2026-12-29: "make a plan for tackling the remaining DecLib
and gemina pieces. Can we inline the eos and face value calculations so that
they run on GPU?"

**Status: proposed.** The questions in section G have a suggested answer each.
Steps run one at a time on Chris's go.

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
- G. Questions
- H. Order of work

## A. What is left

DecLib++, from `cmake/host-loop-allowlist.txt` (category `kernel`), which a
test keeps exact:

| Piece | File | Lines | Runs | Section |
|---|---|---|---|---|
| Block, directional and sector stencils at walls and cut cells | `src/stag/interior.cpp` | 42 | hand-written loops, some in Kokkos, some on the host | C |
| Fluxes and traces through the walls of dual-hosted forms | `src/stag/interior.cpp` | 12 | hand-written, wall entries only | D |
| Penalties, inflow data and energy rate of `SkewLieDerivative` | `src/operators/skew.cpp` | 17 | host, wall entries only | D |
| TRiSK wall and open-boundary closures | `src/stag/trisk.cpp`, `src/operators/trisk_closure.cpp`, `trisk_open.cpp`, `data_sites.cpp` | 25 | host, lists of boundary sites | D |
| Natural data of the Galerkin star and of its transpose | `src/stag/galerkin.cpp` | 4 | host | E |
| Matrix-free Galerkin mass matrix (opt-in) | `src/stag/galerkin.cpp`, `src/operators/hodge_star.cpp` | 6 | Kokkos | E |
| Collocation star in 3D between walls | `src/stag/collocation.cpp` | 14 | products of matrices; the generated chain is 1.2 to 2.6 times slower | E |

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

The hand-written loops of both libraries over a whole grid are therefore the
block stencils at walls, the opt-in Galerkin mass matrix and GEMINA-DEC's
set-up and statistics. Everything else on the lists touches boundary entries,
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

```cpp
struct PointSource {
    std::string code;              // C++ text: the headers the function needs, one after the other
    std::string type;              // "gemina::kernels::CellThermodynamics<gemina::kernels::Nasg>"
    std::vector<Scalar> constants; // passed to its constructor
    std::vector<PointTable> tables; // arrays it reads (a tabulated cold curve), as kernel arguments
};
class PointFunction { /* ... */ virtual const PointSource* source() const { return nullptr; } };
```

- The generated source holds `code` once per function type, builds the object
  from the constants and calls `operator()(const S* in, S* out)` where it
  calls the pointer today. A function without `source()` runs as it does now.
- **The text, not a path to a header.** The key of a kernel is a hash of its
  source. If the source said `#include <gemina/...>`, a changed header would
  leave the key as it is and the cache would hand out the old kernel. It also
  lets an installed application compile kernels without its headers. CMake
  turns the kernel headers into a string at build time
  (`declib_embed_kernel_headers()`), and the library compiles the same
  headers, so there is one copy of the code.
- **Constants are arguments.** The heat capacity of a gas comes with the
  launch, as the run-time scalars do, so one kernel serves every parameter
  set.
- **Derivatives.** `Op::Call` has five modes: value, `f'(x)v`, Jacobian,
  `f''(x)[v,w]` and Hessian. The generated code gets them from dual numbers of
  its own (`Dual`, `HyperDual`: DecLib++ takes over GEMINA-DEC's
  `core/dual.hpp`, 147 lines, and GEMINA-DEC uses it from there). The function
  object is the same for all.
- **Errors.** A function reports with `declib::kernel::fail(code)`, which sets
  a flag of the launch: an atomic maximum of the code and the entry it
  occurred at. After the loop the host reads it, runs the function once more
  on that entry's values on the host, and throws the message it writes, on
  every rank. The message is as good as today's, and a kernel never throws.
- **Limits inside a kernel**: no allocation, no virtual call, no static data
  that is not `constexpr`. A header that breaks them fails to compile for a
  device; on the host the lint of B.4 finds it.

### B.3 GEMINA-DEC: the equation of state as a type

- `kernels/eos.hpp`: one plain struct per family (`Nasg`, which holds the
  ideal, stiffened and Noble-Abel gases, `VanDerWaals`, `Jwl`, `MieGruneisen`)
  with `point_values`, `intensive_state`, `helmholtz` and `response` as
  templates on the number type. The class `EquationOfState` keeps its
  interface and calls them, so configurations, initial conditions and checks
  do not change.
- The kernels become `CellThermodynamics<Eos>` and so on. `EquationOfState`
  names its type and its constants for `PointSource`. A type that a user adds
  without a kernel struct runs on the host as today.
- **The Mie-Grüneisen cold curve** is a table of Hermite cells: a table
  argument.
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
- A **lint** compiles every embedded header with only `<cmath>`,
  `<type_traits>` and a stub for the function attribute, `-fno-exceptions
  -fno-rtti`: no allocation, no throw, no virtual call gets through.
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

## D. Closures and data at walls

All of these write or read values on the boundary. Once boundary spaces have
fields in the representation, each is a statement on a face stratum:

- **Traces and fluxes of dual-hosted forms** (12 lines): the value outside is
  a sum over the row next to the wall, the statement kind `Region::Outside`
  that natural data use.
- **`SkewLieDerivative`** (17 lines): penalties are `tau * (trace(u) - g)` on
  inflow faces, picked by the sign of the normal flux: a select. The energy
  rate is a reduction over the boundary.
- **TRiSK closures** (25 lines): `DataSite` lists the terms of each site by
  local index. Written as statements by class of boundary edge, they get exact
  derivatives and run where the rest runs. The corners are classes of their
  own.
- **Writing data in the user's language**: `Stencil::write_data(axis, side,
  value)` and `StencilOperator` gives its result natural data. The internal
  statement exists (`DataWrite`); what is missing is the interface, its Python
  binding and a test per orientation.

Done when `explain()` of GEMINA-DEC's curl form between walls shows no
node-by-node step but the solves.

## E. Hodge stars

- **Natural data of the Galerkin star** (4 lines): rows of a matrix between
  boundary and interior. `MatrixStencil` writes wall columns already; the
  transposed rows are the ones missing.
- **Matrix-free Galerkin mass matrix** (6 lines, opt-in): a sum over
  quadrature points or tensor factors. The default star runs generated rows,
  whose weights on mapped grids are loaded per point. Suggested: measure once
  against the generated rows on 64³; if the opt-in is not faster, remove it,
  else write it as a chain of three one-dimensional steps, as the collocation
  star has.
- **Collocation star in 3D between walls**: the chain of kernels is 1.2 to 2.6
  times slower than the matrices there. The time goes to the wall rows of the
  Chebyshev sweeps, which run outside the interior box. The loops by wall
  class (pull request #250) give each such row loop constants. Measure first:
  that alone may close the gap. Then the 14 lines go, and `-declib_chains`
  with them.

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

## G. Questions

1. **Order: the equation of state first (B), or the wall pieces (C, D)?**
   Suggested: B. It answers a need GEMINA-DEC has today; C and D are a matter
   of completeness.
2. **Function text in the kernel, or a path to headers?** Suggested: the text
   (B.2), for the cache and for installed applications.
3. **Which GPU is the target** (CUDA, HIP, SYCL)? The generator writes Kokkos
   and does not care; the script of B.4 and the compiler flags do. Suggested:
   CUDA first.
4. **Do `Dual` and `HyperDual` move to DecLib++?** Suggested: yes, as
   `declib/kernel/dual.hpp`, a public header.
5. **On the host, inline as well or keep the call?** Suggested: inline where
   the function says it has no iteration, else keep the call, and decide by
   the measurement.
6. **The matrix-free Galerkin mass matrix**: remove it if it is not faster
   than the generated rows? Suggested: yes.
7. **Block rules at walls** (C) are the largest piece, and all of them run
   today, part of them on the host. Do it, or leave it until someone needs them
   on a device? Suggested: do it last.

## H. Order of work

Each step is one pull request per repository with tests, documentation and its
measurements in this file.

1. **DecLib++: point functions that hand over their code** (B.2, B.4): the
   interface, embedded headers, dual numbers, the error flag, the device
   generator on the CPU, the lint. Done when a test function with an
   iteration, a table and an error runs in every mode in both generators and
   gives the values, derivatives and messages of the call.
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
   then the user's language (three pull requests).
6. **Hodge stars** (E): the measurements first, then what they call for.
7. **GEMINA-DEC: statistics and backend loops** (F), with the reductions per
   component in DecLib++.
8. **Block, directional and sector rules at walls** (C): linear rules, then
   nonlinear, then cut cells (three pull requests).
9. **The audit again**: the category `kernel` of the allowlist is empty, or
   each line left says why, and both libraries' tests run with every step
   compiled.
