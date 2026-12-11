# Baseline for the stencil DSL plan: what a composed operator costs today

`fusion_baseline.cpp` (built against a DecLib++ build tree by
`run_baseline.sh <build dir>`, results in `results-baseline.txt`) times two
operators on straight 0-forms of a periodic box, and the tangent of the
first:

- `A(u) = ⋆⁻¹ d ⋆ d u + u³` (the residual of `examples/nonlinear_poisson.py`,
  with one graph node per operator),
- `B(u) = ⋆⁻¹ d ⋆ ((1 + u²) ∧ d u)` (a nonlinear diffusion, with the cup
  product),
- `DA(u) v`, the matrix-free Jacobian action of `A`.

Each is evaluated

1. as a `ComposedOperator` (the library as it is),
2. by one hand-written kernel in the style of the library's kernels
   (`Kokkos::MDRangePolicy`, the dimension and the operator chosen at run
   time, the star ratios divided at every point), writing a local vector
   and scattering it, or writing the owned values directly,
3. by the same kernel specialized at compile time with the ratios hoisted
   into coefficient fields, still under `MDRangePolicy`,
4. by the kernel a code generator would emit: specialized, one vectorized
   loop per grid row, without and with the hoisted ratios.

All variants agree with the composed operator to round-off (the program
checks this first). Kernels launched per application are counted with the
Kokkos profiling hooks. Every application includes one ghost exchange of
the argument.

## Results

Xeon at 2.1 GHz (4 cores of a shared virtual machine), GCC 13, `-O3`,
Kokkos OpenMP backend, best of 20 applications, in milliseconds on 1 / 4
threads. Timings on this machine vary by 10 to 20% between runs.

3D, 128³ cells (2 097 152 dofs):

| | kernels | `A(u)` | `B(u)` | `DA(u) v` |
|---|---|---|---|---|
| composed operator | 9 to 14 | 580 / 233 | 988 / 340 | 554 / 250 |
| one kernel, library style | 1 | 206 / 62 | 239 / 76 | 178 / 88 |
| specialized and hoisted, `MDRangePolicy` | 1 | 93 / 29 | | |
| specialized, row loops, ratios divided in the loop | 1 | 23 / 9.1 | | |
| generated-style (specialized, hoisted, row loops) | 1 | 15 / 7.9 | 16 / 7.1 | 16 / 6.5 |
| composed over generated-style | | 38× / 30× | 61× / 48× | 36× / 38× |

2D, 1024² cells (1 048 576 dofs):

| | kernels | `A(u)` | `B(u)` | `DA(u) v` |
|---|---|---|---|---|
| composed operator | 7 to 11 | 221 / 87 | 315 / 131 | 216 / 83 |
| one kernel, library style | 1 | 61 / 24 | 57 / 21 | 72 / 24 |
| specialized and hoisted, `MDRangePolicy` | 1 | 32 / 11 | | |
| specialized, row loops, ratios divided in the loop | 1 | 7.7 / 2.4 | | |
| generated-style | 1 | 5.3 / 1.9 | 5.2 / 2.0 | 7.6 / 2.1 |
| composed over generated-style | | 42× / 46× | 60× / 64× | 29× / 40× |

Other numbers at 128³: one ghost exchange of `u` takes 2 ms; `d u` alone
(the library's kernel, three strata) takes 129 / 49 ms; the reverse sweep
`DA(u)ᵀ w` of the composed operator takes 107 / 80 ms.

## What the numbers say

1. **Fusion alone is worth 3 to 6×.** One kernel in the library's own
   style replaces 7 to 14 kernels, four or more intermediate forms, and a
   local-to-global copy and a ghost exchange per intermediate.
2. **Specialization is worth more than fusion: another 8 to 15×.** The
   library's kernels interpret small tables on the device (`StencilTerm`
   rows, `CupTerm` rows, the `FusedInstruction` tape, the run-time options
   of the extrusion kernel). Fixing the expression at compile time and
   hoisting the state-independent ratios of measures out of the loop
   (seven divisions per point in `A`), still under `MDRangePolicy`, gives
   about 2×; replacing `MDRangePolicy` by one vectorized loop per grid row
   gives another 4 to 6×. Under row loops the hoisting alone accounts for
   1.2 to 1.5×. Only generated code gets this: an interpreter of a richer
   tape would stay near the second row of the tables.
3. **The generated-style kernel looks memory bound** on 4 threads: about
   260 Mdof/s at 128³, some 15 GB/s counting the coefficient fields, and
   only 2× faster than on one thread. The next
   gains are fewer or smaller coefficient fields (constants on uniform
   grids, one-dimensional factors on rectilinear grids) and blocking, not
   arithmetic.
4. **The matrix-free kernels are slower than assembled matrices today.**
   The reverse sweep, which applies d and ⋆ through their cached
   assembled matrices (`MatMultTranspose`, the default
   `LinearOperator::apply_transpose`), is 3 to 5× faster than the forward
   sweep through the matrix-free kernels.
5. **Tangents fuse like values.** The Jacobian action of `A` as one kernel
   (value and derivative of `u³` computed in the same loop as the stencil)
   is 30 to 40× faster than the forward sweep over the graph.

## Changes that do not need a compiler

Found on the way, each independent of the plan (listed in `TODO.md`):

- `StencilOp::apply_local` and `apply_ghosted` (`src/stag/stencil.cpp`):
  loop over grid rows with a vectorized inner loop instead of
  `MDRangePolicy` on host backends, resolve the layout strides outside
  the loop, and multiply by a ratio computed once instead of dividing
  `scale_num / scale_den` at every point.
- `StencilOp::apply` writes a local vector and copies it to the global
  one; kernels can write the owned values of the global vector directly.
- `Compose::apply` and the transposes of `Compose` and `Combination`
  (`src/operators/linear_operator.cpp`) create a new form, and so a new
  PETSc vector, on every application.
