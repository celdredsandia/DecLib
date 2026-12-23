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
threads. Timings on this machine vary by 10 to 20% between runs. The
numbers are those of `main` on 2026-12-17; the first run, on 2026-12-10,
gave the same ratios at 128³ (30 to 61×).

3D, 128³ cells (2 097 152 dofs):

| | kernels | `A(u)` | `B(u)` | `DA(u) v` |
|---|---|---|---|---|
| composed operator | 9 to 14 | 499 / 181 | 735 / 280 | 467 / 200 |
| one kernel, library style | 1 | 138 / 45 | 144 / 49 | 155 / 52 |
| specialized and hoisted, `MDRangePolicy` | 1 | 66 / 19 | | |
| specialized, row loops, ratios divided in the loop | 1 | 19 / 6.7 | | |
| generated-style (specialized, hoisted, row loops) | 1 | 13 / 4.7 | 13 / 5.8 | 14 / 6.0 |
| composed over generated-style | | 38× / 38× | 57× / 48× | 32× / 33× |

2D, 1024² cells (1 048 576 dofs):

| | kernels | `A(u)` | `B(u)` | `DA(u) v` |
|---|---|---|---|---|
| composed operator | 7 to 11 | 223 / 72 | 310 / 108 | 201 / 68 |
| one kernel, library style | 1 | 64 / 19 | 66 / 27 | 67 / 19 |
| specialized and hoisted, `MDRangePolicy` | 1 | 43 / 11 | | |
| specialized, row loops, ratios divided in the loop | 1 | 4.6 / 1.9 | | |
| generated-style | 1 | 2.9 / 1.7 | 3.2 / 2.2 | 3.0 / 2.2 |
| composed over generated-style | | 76× / 43× | 96× / 50× | 66× / 32× |

Other numbers at 128³: one ghost exchange of `u` takes 2 ms; `d u` alone
(the library's kernel, three strata) takes 106 / 35 ms; the reverse sweep
`DA(u)ᵀ w` of the composed operator takes 99 / 82 ms.

## What the numbers say

1. **Fusion alone is worth 3 to 6×.** One kernel in the library's own
   style replaces 7 to 14 kernels, four or more intermediate forms, and a
   local-to-global copy and a ghost exchange per intermediate.
2. **Specialization is worth more than fusion: another 8 to 22×.** The
   library's kernels interpret small tables on the device (`StencilTerm`
   rows, `CupTerm` rows, the `FusedInstruction` tape, the run-time options
   of the extrusion kernel). Fixing the expression at compile time and
   hoisting the state-independent ratios of measures out of the loop
   (seven divisions per point in `A`), still under `MDRangePolicy`, gives
   about 2×; replacing `MDRangePolicy` by one vectorized loop per grid row
   gives another 4 to 15×. Under row loops the hoisting alone accounts for
   1.1 to 1.5×. Only generated code gets this: an interpreter of a richer
   tape would stay near the second row of the tables.
3. **The generated-style kernel looks memory bound** on 4 threads: about
   440 Mdof/s at 128³, some 25 GB/s counting the coefficient fields, and
   less than 3× faster than on one thread. The next
   gains are fewer or smaller coefficient fields (constants on uniform
   grids, one-dimensional factors on rectilinear grids) and blocking, not
   arithmetic.
4. **The matrix-free kernels are slower than assembled matrices today.**
   The reverse sweep, which applies d and ⋆ through their cached
   assembled matrices (`MatMultTranspose`, the default
   `LinearOperator::apply_transpose`), is 2 to 7× faster than the forward
   sweep through the matrix-free kernels.
5. **Tangents fuse like values.** The Jacobian action of `A` as one kernel
   (value and derivative of `u³` computed in the same loop as the stencil)
   is 30 to 65× faster than the forward sweep over the graph.

## Changes that do not need a compiler

Found on the way, each independent of the plan, and done in pull request
#172 by Chris's decision of 2026-12-17 (there, at 128³ on one / four
cores, `d u` takes 17 / 7.4 ms and the composed `A(u)` 159 / 63 ms):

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

## Generated kernels with groups (step 2b)

`RESULTS=step2b run_baseline.sh <build>` adds the rows "compiled
(generated kernels)": the same graphs as `ComposedOperator`s with
`Evaluation::Compiled`, so that consecutive lowered nodes run as one
generated kernel (`results-step2b.txt`, Release build, host OpenMP):

| `A(u)` | composed | generated-style | compiled | compiled / generated-style |
|---|---|---|---|---|
| 3D 128³, 1 thread | 113 ms | 14.8 ms | 16.5 ms | 1.12 |
| 2D 1024², 1 thread | 48.3 ms | 2.35 ms | 2.75 ms | 1.17 |
| 3D 128³, 4 threads | 70.0 ms | 8.6 ms | 6.9 ms | 0.80 |
| 2D 1024², 4 threads | 18.8 ms | 2.19 ms | 2.27 ms | 1.04 |

The acceptance of step 2 (within 1.5× of the generated-style kernel) is
met for `A`. The compiled kernel reads the ratios of measures from
coefficient fields instead of hoisting constants, and still comes within
12 to 17 percent on one thread. Compiling the program takes 2.7 to 3.6 s,
once per cache. `B` keeps its wedge node by node (8 kernels, 239 ms in 3D
on one thread) until the cup products are lowered (step 4).

Row tiles (`-row_tile J,K`: J rows times K planes per parallel iteration)
change little at 128³: 1x1, 8x8, 32x4, 128x2 and 16x16 are within the
run-to-run noise of about 15 percent on one and four threads, so the
default stays one row per iteration.

## Derivatives and assembly (step 3)

`benchmarks/derivative_benchmark -evaluation both` gives every graph a
row node by node and a row compiled (`results-step3c.txt`, Release build,
one thread). For the graphs whose nodes all lower:

| graph | evaluation | JVP | VJP | Jacobian assembly | adjoint-graph Jacobian |
|---|---|---|---|---|---|
| `⋆⁻¹d⋆d u`, 128², node / compiled | 0.29 / 0.029 ms | 0.54 / 0.028 | 0.55 / 0.032 | 9.5 / 2.9 | 11.7 / 2.8 |
| `⋆⁻¹d⋆d u + u³ + eᵘu`, 128² | 0.88 / 0.34 | 2.90 / 0.18 | 2.72 / 0.18 | 12.1 / 2.7 | 23.3 / 6.9 |
| same, 32³ | 2.34 / 0.99 | 7.31 / 0.52 | 6.84 / 0.53 | 33.2 / 7.8 | 62.1 / 18.0 |

- The Jacobian products run the compiled tangent and adjoint operators:
  about one compiled evaluation, 10 to 20 times faster than the sweeps.
- Generated assembly is 3 to 5 times faster than the products of the node
  matrices. The timings include building the matrix (COO preallocation)
  each time; `assemble_into` refills a matrix in place and skips it. How
  the time splits between the fill kernel and PETSc was not measured.
- The compiled evaluation of `⋆⁻¹d⋆d u + u³ + eᵘu` costs more than its
  compiled tangent (0.34 against 0.18 ms in 2D); not investigated here,
  left to step 6 (scheduling).
- Graphs with cups, interior products or the material star gain nothing
  yet (those nodes run node by node until steps 4 and 5); the shallow-water
  tendency gains only in its sweeps (2.9 to 2.0 evaluations).
- Compiling the derivative operators' kernels takes 3.5 to 9 s per graph
  with a cold cache, once.

## Cup products (step 4b)

With the cup products lowered, `B = ⋆₀⁻¹ d ⋆₁ ((u u + 1) ⌣ d u)` compiles
with no node left node by node: one group of six steps
(`results-step4b.txt`, Release build, same machine and sizes as above).

| grid, threads | composed | generated-style | compiled | compiled / generated-style |
|---|---|---|---|---|
| 3D 128³, 1 thread | 415 ms | 15.7 ms | 19.1 ms | 1.21 |
| 2D 1024², 1 thread | 145 ms | 3.64 ms | 4.61 ms | 1.27 |
| 3D 128³, 4 threads | 145 ms | 4.46 ms | 6.26 ms | 1.40 |
| 2D 1024², 4 threads | 51.6 ms | 1.55 ms | 1.66 ms | 1.07 |

The acceptance of step 2 (within 1.5× of the generated-style kernel) is
now met for `B` too, and the compiled `B` is 22 to 31 times faster than
the composed operator. The gap to the generated-style kernel is larger
than for `A` (1.07 to 1.40 against 1.04 to 1.17 in this run). Not
measured, but the likely cause: the compiled cup rows recompute the
inlined `u u + 1` and `d u` at every corner they read, where the
hand-written kernel shares them between neighbouring rows. Sharing values
between rows is a scheduling question, left to step 6. The composed timings of this run are slower
than those of step 2b on the same graph (415 against 239 ms in 3D); the
machine was shared with other work and the composed rows are not used
for the acceptance.

## Stars and products in the derivative benchmark (step 4c)

`benchmarks/derivative_benchmark -part ops -dim 2 -N 128` after steps 4b
and 4c (`results-step4c.txt`, Release build, one thread; times of the
derivatives as multiples of one evaluation, as in step 3):

| graph | evaluation, node / compiled | VJP, node / compiled | Jacobian assembly, node / compiled |
|---|---|---|---|
| high-order star (Full, order 4), 1-forms | 1.42 / 0.47 ms | 2.2 / 0.59 ms | 26.1 / 19.0 ms |
| material star (harmonic), in (c, x) | 2.99 / 2.20 ms | 12.4 / 9.6 ms | 51.6 / 28.2 ms |
| cup 1 ⌣ 1 | 0.26 / 0.021 ms | 1.40 / 0.072 ms | 4.9 / 4.7 ms |
| Whitney cup | 2.52 / 0.15 ms | 17.5 / 0.19 ms | 40.0 / 21.3 ms |

- The high-order star runs 3 times faster compiled (the tensor-product
  sum with its factors as tables, against the hand kernel with its
  zero-weight branches), the cups 12 to 17 times (the node-by-node cups
  are host loops).
- The material star's adjoint in its coefficient stays the node's own
  (`NaryOperator::lowers_adjoint`): compiled in gather form it recomputed
  the derivative of each pair's weight for every sample that reads a
  coefficient value and took 24 ms against 9.7 ms node by node. Its
  tangent, and its transpose in the form, are compiled.
- The cup of a form with itself (`a ⌣ a`) has a compiled adjoint about as
  fast as node by node (1.1 against 1.0 ms): the gather form reads each
  value through both arguments. Sharing the partial derivatives between
  neighbouring points is a scheduling question for step 6.

## TRiSK operators (step 4d)

The same benchmark with the TRiSK rows (`results-step4d.txt`, Release
build, one thread, 2D N = 128, metric weights; measured while another
build's tests ran on the other cores, so the absolute times are noisy):

| graph | evaluation, node / compiled | VJP, node / compiled | Jacobian assembly, node / compiled |
|---|---|---|---|
| W | 0.14 / 0.057 ms | 0.45 / 0.043 ms | 135 / 7.3 ms |
| kinetic energy | 0.22 / 0.037 ms | 0.64 / 0.053 ms | 18 900 / 2.6 ms |
| mass flux (h, u) | 0.46 / 0.047 ms | 1.5 / 0.17 ms | 26 800 / 15.8 ms |

- W, R and Phi are matrices assembled on the host; compiled they are
  stencil rows whose weights are constants where they are uniform and
  coefficient fields elsewhere, 2.4 times faster than the matrix product
  for W and 6 to 10 times for the kinetic energy and the mass flux, which
  node by node chain a star, pointwise products and two matrix products.
- The node-by-node Jacobians of the kinetic energy and the mass flux have
  no assembly of their own and are assembled column by column (19 and 27
  s on 128² cells); the generated assembly writes them in 3 and 16 ms.
- The compiled adjoint of the kinetic energy costs 6.8 evaluations (0.25
  ms, still below the node-by-node 0.42 ms): the gather form recomputes
  the inlined star at every edge of each row it reads. Hoisting the star
  into its own value is a scheduling question for step 6.

## Scalings by reductions (step 4e)

A form scaled by pairs, inner products, sums and their arithmetic, in the
derivative benchmark and timed alone (`results-step4e.txt`, Release build,
one thread, 2D N = 128; measured while another build's tests ran, so the
absolute times are noisy):

| graph | evaluation, node / compiled | JVP, node / compiled | VJP, node / compiled |
|---|---|---|---|
| ⟨a, b⟩ / √((a, a) + 1) x | 0.31 / 0.41 ms (alone: 0.33 / 0.27) | 1.9 / 1.0 ms | 1.9 / 0.55 ms |
| ⟨a, b⟩ x | 0.13 / 0.09 ms | | |
| (a, a) x | 0.27 / 0.11 ms | | |

- A reduction is a reduce kernel and an `MPI_Allreduce` before the step's
  kernel. The first reduce kernels used one flat index per cell (three
  integer divisions each) and summed into the reducer's reference: 0.5 ms
  for 33 000 values. Row loops with a local accumulator, as the statement
  kernels use, brought that to the cost of `VecDot`.
- The scaling evaluates about as fast as the node-by-node `VecDot`s; the
  inner product gains most (2.5x), since node by node it applies the mass
  into a temporary first.
- The compiled tangent and adjoint operators cost 3 and 1.75 evaluations,
  where node by node they are cheaper than an evaluation: the node-by-node
  derivative is a rank-one operator whose covector is computed once per
  point and reused, while each compiled derivative node computes the
  forward reductions again (one launch per reduction and per node). The
  Jacobian-vector products, which rebuild the derivative each time, are 2x
  (JVP) and 3.5x (VJP) faster compiled. Sharing equal reductions between
  steps and one launch for the independent reductions of a step are
  scheduling questions for step 6.

## Extrusions on pencils (step 5a)

The extrusion interior product i_X h in the derivative benchmark
(`results-step5a.txt`, Release build, one thread, 2D N = 128, periodic;
times in ms, the derivative columns of the results file converted from
multiples of each row's evaluation):

| scheme | evaluation, node / compiled | tangent | adjoint | Jacobian assembly |
|---|---|---|---|---|
| centered | 11.0 / 0.09 | 22.7 / 0.13 | 23.1 / 0.18 | 34.9 / 14.5 |
| centered, order 4 | 21.5 / 0.56 | 44.2 / 0.74 | 45.4 / 1.13 | 105 / 44.3 |
| upwind | 12.2 / 0.16 | 27.5 / 0.16 | 26.3 / 0.21 | 34.8 / 12.6 |
| WENO5-Z | 16.0 / 0.86 | 47.3 / 2.6 | 46.7 / 30.8 | 60.9 / 26.6 |
| TENO5 | 15.1 / 2.0 | 50.7 / 2.7 | 57.4 / 32.0 | 96.7 / 28.7 |
| d i_X h, WENO5-Z, X fixed | 16.4 / 1.7 | 34.4 / 4.0 | 30.3 / 29.9 | 44.4 / 17.3 |

- Evaluation is 7 to 120 times faster: the node-by-node kernel is general
  (stencil plans, per-face loops over candidates, run-time scheme
  switches), the generated one is the scheme's arithmetic at constant
  offsets. The reconstructions are the kernel's own templates evaluated on
  an IR number type, so the generated code performs the same operations.
- The compiled tangents cost 1 to 3 evaluations. The gather-form adjoints
  of the WENO and TENO schemes cost 15 to 36 evaluations (still as fast as
  node by node or faster): each output value recomputes the
  reconstructions of every face whose stencil reads it.
  Buffering the face weights and values between two kernels (G.2) is what
  removes that; it is the largest gain left for step 6. The same
  recomputation makes the 3D adjoint in X of WENO-Z5 with sixth-order
  velocities 570 000 DAG nodes (a ten-minute compile), so derivative steps
  over 150 000 nodes stay the node's own for now.
- Generated Jacobian assembly is 2 to 3.5 times faster; the assembly of
  the adjoint graph's Jacobian (the last column of the results) takes
  about as long as node by node for the nonlinear schemes (4.7 against
  5.3 s for WENO5-Z), for the same recomputation.

## Limited extrusions (step 5b, first part)

The same benchmark with the limiters (`results-step5b.txt`; 2D N = 128,
one thread, ms, node by node / compiled):

| scheme | evaluation | tangent | adjoint | Jacobian assembly |
|---|---|---|---|---|
| MC limiter | 13.6 / 1.04 | 59.7 / 1.49 | 60.3 / 3.04 | 64.6 / 21.4 |
| MP5 | 14.3 / 2.86 | (approximate: node by node) | | 43.5 / 44.5 |
| PPM | 15.1 / 2.25 | (approximate: node by node) | | 42.2 / 44.6 |

- Evaluation is 5 to 13 times faster. The limiter's selections are
  branches in the generated code; MP5 and PPM evaluate both bounds of
  their intervals before choosing, the kernel only where it needs them.
- The MC adjoint is 20 times faster than node by node and costs three
  evaluations: its stencil is narrow (three cells), so the gather form
  recomputes little, unlike WENO's.
- MP5 and PPM keep approximate node derivatives, so their derivative
  graphs stay node by node; with piecewise derivatives taken from the
  statements they would compile too.

## Bounded extrusions and mixing ratios (step 5b, second part)

Second run of the same command (`results-step5b.txt`, second table; ms, node
by node / compiled). MP5 and PPM now report piecewise derivatives on
periodic axes (their WENO5 fallback, the only part that reads the
domain-mean epsilon, runs only next to walls and irregular cells).

| scheme | evaluation | tangent | adjoint | Jacobian assembly |
|---|---|---|---|---|
| MP5 | 14.2 / 2.76 | 96.6 / 4.9 | 96.7 / 83.2 | 108.9 / 27.1 |
| PPM | 14.6 / 2.03 | 91.5 / 4.9 | 92.8 / 77.0 | 101.3 / 27.9 |
| WENO5-Z, positive bound | 14.9 / 0.92 | 89.4 / 3.0 | 89.7 / 72.9 | 104.6 / 26.1 |
| mixing ratio (WENO5-Z, bound) | 23.7 / 4.17 | 190.5 / 7.9 | 2226 / 1109 | 821 / 38.3 |

- Evaluation is 5 to 16 times faster, tangents 12 to 30 times, the
  Jacobian assemblies 4 to 21 times (the mixing ratio's node assembly
  goes through the frozen extrusion node's coloring).
- The adjoints are barely faster than node by node (30 to 266
  evaluations): the gather form recomputes the whole face expression,
  bound and clips included, at every point that reads it, and with a mixing
  ratio that expression holds two reconstructions, the ratio interval and
  two clips per target. Buffering the face values between kernels (G.2,
  step 6) is what removes this.
- Kernel build times grow with the expression: 9 s for the bounded
  WENO-Z5 adjoint, 23 s for the mixing ratio's (cached afterwards).

## Reference states (step 5b, third part)

An offset reference in one pass (`results-step5b.txt`, third table):
evaluation 14.7 -> 0.97 ms, 15 times faster; the deviation and the
reference's centered face values are a few more reads per face. Its node
derivative in X is approximate, so the derivative graphs stay node by node
(32 to 35 compiled evaluations, as fast as before); the derivatives in the
form compile (tests).


## Block stencils and the loop node (step 5c)

Block, directional and sector stencils lower on periodic axes through the
loop node: a `Dot` of a matrix table's row over a `Pack` of values, emitted
as a local array and a call of a small loop (`results-step5c.txt`, 2D,
N = 128, one thread, ms, node / compiled):

| scheme | evaluation | tangent | adjoint | Jacobian assembly |
|---|---|---|---|---|
| block WENO5-Z (fixed epsilon) | 48.3 / 9.5 | 151.7 / 30.7 | 160.4 / 187.3 (node's) | 242.3 / 301.8 |
| directional WENO3 (domain mean) | 57.7 / 5.5 | node's | node's | node's |

- Evaluation is 5 to 10 times faster. A block face does about 25 times
  the work of a pencil face (2D WENO5 blocks: the 25-cell least-squares map
  and the 15 x 15 indicator form per side), so the compiled block kernel
  stays ten times slower than the compiled pencil one (0.86 ms).
- The dot loop is a non-inlined function. Inlined, GCC unrolls every loop
  of every dot into straight-line code: a 2D directional WENO5 kernel
  (4,641 dots) built for over ten minutes instead of 18 s, for 10% faster
  evaluation (block WENO5-Z: 8.53 against 9.49 ms).
- The gather-form adjoints of nonlinear block weights stay the node's own
  (`BilinearOperator::lowers_adjoint()`): the 2D WENO-Z5 block adjoint was
  7.5 MB of code (thirteen minutes to build), because it recomputes the
  blocks of every face that reads a cell. Buffering (G.2, step 6) removes
  that recomputation.
- The generated Jacobian assembly is 1.25 times slower than the node's
  dual-number one: one tangent per column, each through the weights'
  derivatives in all the block's indicators. The node folds those into a
  few inputs (the indicators and slopes) before chaining to the cells; the
  same split in the statements (derivatives in the inputs, then their
  gradients) is step 6 work.
- The block nodes do not carry the chain rule of the domain-mean epsilon
  (`epsilon_chain()` is pencils only), so with it their derivatives are
  approximate and their derivative graphs stay node by node (directional
  WENO3 above); the statements differentiate through the reduction. The
  node rule to add is part of the audit (step 8).

### Limiters on blocks (step 5c, second part)

Barth and Jespersen's limited linear blocks, the face bound, offset and
ratio references and mixing ratios on blocks lower too
(`results-step5c.txt`, second table; 2D, N = 128, one thread, ms, node /
compiled):

| scheme | evaluation | tangent | adjoint | Jacobian assembly |
|---|---|---|---|---|
| block limited, positive | 14.2 / 2.2 | 105.8 / 6.9 | 312.7 / 23.6 | column by column / 60.9 |
| block WENO5-Z mixing ratio, positive | 95.8 / 29.7 | 691.1 / 49.3 | 1189 / 1182 (node's) | column by column / 308.1 |

- The limited linear block's slopes are an n x (3^n - 1) matrix table (2 x 8
  in 2D) over the differences v_q - v_C (every cell of the 3^n block takes
  part on periodic axes, so the least-squares weights are constants) and its
  limiter is a minimum of selections over the vertices: a small kernel
  whose gather-form adjoint compiles (13 times faster than the node's).
- The block mixing ratio costs three block WENO5-Z evaluations (9.5 ms):
  the carrier's reconstruction, alpha's, and the face ratio's cancellation
  guard, a selection on the sum of |lam_m v_m| over the per-cell weights of
  the carrier's reconstruction (formed from the face functionals applied
  to the least-squares maps). The pencil mixing ratio is seven times
  cheaper (4.2 ms), as the pencils are against the blocks without
  limiters.
- These nodes have no assembly path of their own (`MatComputeOperator`,
  one product per column: over ten minutes for the limited block's
  Jacobian on 128^2); the generated assembly takes 61 and 308 ms.
- The compiled second-order adjoint of the limited block (33 evaluations)
  dominates its 92 s of kernel builds.

## The frozen extrusion node (step 5d, first part)

The frozen extrusion node E(s, omega; w, beta; rho), which the Picard
linearizations of the interior product lower to through `frozen_apply()`,
lowers as the interior product's statements with the roles of its inputs
apart (`results-step5d.txt`; 2D, N = 128, one thread, ms, node / compiled):

| graph | evaluation | tangent | adjoint | Jacobian assembly |
|---|---|---|---|---|
| frozen_apply of the WENO5-Z linearization (X, h, b) | 16.3 / 0.90 | 65.7 / 20.7 | 69.5 / 85.2 | column by column / 48.9 |
| frozen extrusion node, WENO5-Z positive (s, omega, w, beta) | 16.5 / 1.14 | 133.4 / 3.1 | 135.9 / 94.7 | column by column / 51.4 |

- Evaluation is 14 to 18 times faster, as for the interior product itself
  (WENO5-Z 0.86 ms after step 5a): the frozen node costs what i_X alpha
  costs, its four inputs read in the same kernel.
- The tangent of the bounded node is 43 times faster; that of the
  frozen_apply graph, whose X and h each feed two roles of the node (side
  and velocity, weights and data), carries the weights' derivative in h
  through the WENO weights (23 evaluations).
- The gather adjoints recompute the weights of every face that reads a
  cell, about as fast as the node's own: buffering (G.2, step 6) is what
  makes them cheap. The derivatives of the limiters' transposes, and the
  adjoints of a mixing ratio in s, omega and the carrier, stay the node's
  (`NaryOperator::lowers_derivative()`, `lowers_adjoint()`): a 2D
  mixing-ratio adjoint is 60 MB of code, the tangent of its transposes
  over 100 MB.
- The node has no assembly of its own (MatComputeOperator, one product per
  column); the generated assembly of the Picard Jacobian takes 49 ms.

## The Lie derivatives (step 5d, second part)

`LieDerivative` lowers as its graph (d i_X alpha + i_X d alpha, the fiber
terms) inlined into one step, and the linear composites (`lie_derivative()`,
`SkewLieDerivative`) as the expansion of their terms (`results-step5d.txt`,
second table; 2D, N = 128, one thread, ms, node / compiled):

| graph | evaluation | tangent | adjoint | Jacobian assembly |
|---|---|---|---|---|
| Lie derivative of a twisted 2-form, WENO-Z5 | 23.4 / 2.05 | 30.2 / 3.7 | 29.3 / 30.9 | column by column / 18.4 |
| Lie derivative of a straight 1-form, WENO-Z5 | 46.6 / 5.5 | 66.6 / 12.7 | 69.9 / 69.5 | column by column / 94.0 |
| SkewLieDerivative of 0-forms, centered | 36.6 / 0.45 | 33.3 / 0.33 | 23.4 / 0.33 | column by column / 4.8 |

- Evaluation is 8 to 11 times faster for the WENO Lie derivatives, a bit
  less than the interior product alone (WENO5-Z 0.86 ms): every face value
  of d i_X alpha is computed for both cells it bounds, and for 1-forms each
  value of d alpha for every pencil that reads it. Buffering (G.2, step 6)
  removes both.
- The skew form is 82 times faster: the node applies four sparse matrix
  products (A, A^T, the stars) and the step is a short stencil.
- Tangents cost about two evaluations. The gather adjoints recompute the
  WENO weights of every face a cell feeds and cost about what the node's
  own adjoint does, as for the frozen extrusion node.
- The transposes inside the skew form and the adjoint fiber term read the
  gather adjoint of the extrusion, twice its reach: they compile on grids
  with twice the scheme's ghost layers and stay node by node otherwise.

## Exterior values and the boundary data nodes (step 5d, fourth part)

Exterior values became a part of every field (reads at an offset, statements
on the ghosted box) so that the boundary data nodes and, next, the extrusion
at walls lower.

- The nodes themselves are copies and selects: what lowering them buys is
  that the graphs around them stay compiled. Before, `with_exterior_values`
  or `impose_inflow` between two lowered nodes split the group, and every
  derivative graph through them kept the node's own derivative; the
  generated assembly refused a graph with any opaque step.
- The exterior statements are pointwise, so they need no exchange: every
  rank writes every copy in its ghosted box from the ghost values it holds.
  The gather adjoint of the inflow condition writes the inflow cells of the
  covector's exterior values the same way, where the node-by-node transpose
  writes the owned cells and folds the copies over the ranks.
- Natural data written on the faces have their corners (cells beyond two
  walls) derived afterwards from the faces and the owned values. Their
  transpose sums the corners back onto the faces
  (`natural_data_transpose()`), which a pointwise gather does not express:
  those adjoints stay node by node (dual 0-forms in 3D, k <= n - 2 with two
  or more walls).
- `with_boundary_values(x, g)` reads g on the boundary space, a `DMShell`
  off the grid. With constant g the lowering spreads it once into a form of
  the grid; with g an argument (boundary data as a differentiable input) it
  would need a gather table from the boundary cells to the faces.
- The kernel interface went to version 8 (`DeclibIn::e`, `DeclibOut::ext`):
  every cached kernel compiles again once.

## The extrusion at walls (step 5d, third part)

The kernel's wall code (fallback stencils, slots beyond the wall, inflow
data, order fallbacks of the velocity samples) lowers by classes of faces
instead of by a separate region per wall layer.

- What the kernel does at a face depends on its position along a wall axis
  only through a few facts (which pencil slots lie beyond the wall, which
  product correction applies). Grouping the faces by those facts gives a
  handful of classes per axis; each class
  is one branch of the kernel's own code at a representative face, so the
  reconstructions see the slots' validity as constants and fold. The faces'
  class ids are tables along the axes, which keeps the kernel independent
  of the grid size and the decomposition.
- Measured (`results-step5d.txt`, third table; 2D, N = 128, walls on both
  axes): WENO5-Z with the domain-mean epsilon evaluates 20.0 -> 2.5 ms, MC
  13.3 -> 1.6 ms; tangents about two to three evaluations, adjoints 5 to 8
  (the periodic WENO5-Z adjoint is 28 to 36: the walls' faces of every
  class are fewer than the faces the gather recomputes). The generated
  Jacobian assembles in 44 and 22 ms.
- The walls' WENO5-Z evaluation is 2.4 times the periodic one (1.06 ms),
  MC 1.6 times. Every face reads two class tables and picks a branch, and
  the velocity samples read their weights from tables in every class
  (constants fold in the periodic kernel), with a select on the exterior
  flag. Constant weights inside class 0 would recover most of it
  (buffering and specialization: step 6).
- Whether a form has exterior values changes which velocity samples the
  kernel reads, and the node's derivatives differentiate a form's exterior
  values only where it has them. A run-time scalar per form (the exterior
  flag) keeps one kernel for both; it multiplies every exterior read, so
  the tangent and adjoint follow the node's convention exactly.
- The adjoint's exterior part at the boundary reads the forward points
  beside each exterior cell, which may belong to other ranks. The gather is
  guarded to the forward points the rank owns, written on the ghosted box,
  and the copies are summed over the ranks afterwards, as the node's
  transposes do with their scattered terms.
- Cold compilation is long: the WENO5-Z tangent, adjoint and second-order
  adjoint at walls took 3.4 min (one branch per class in each).

## The TRiSK PV flux and mass flux ratio (step 5e, first part)

`TriskQ` and `MassFluxRatio` (operators and graph nodes) lower: Q as W's
rows split by the kind of each coefficient times shifted edge values, the
edge values (centered, APVM, WENO) and the ratio's depths computed in the
kernel, the WENO pencils and the ratio's lines as matrix rows built from
the operators' own local index lists (`MatrixStencil::create_local`).
Their nodes are now exact in the potential vorticity and the mass for
WENO too (the weights differentiated by forward mode, the upwind side
fixed by the sign of an input).

- Measured (`results-step5e.txt`; 2D, N = 128, periodic): the APVM PV flux
  evaluates 6.8 -> 1.1 ms, the WENO5 one 3.3 -> 2.3 ms, the WENO5 ratio
  0.63 -> 0.60 ms (against the node's recompute). The generated Jacobians
  assemble in 100 ms, 77 ms and 27 ms, against 71 s, 20 s and 8.6 s column
  by column.
- The WENO5 PV flux gains little because each of an edge's ten or so W
  columns reads a shifted edge value, and the fused kernel recomputes the
  WENO reconstruction at each one (the APVM value is cheap enough to
  recompute). Storing the edge values once per step is the buffering of
  G.2 (step 6).
- The compiled tangents and adjoints cost one to five compiled
  evaluations, but the nodes' own are cheaper still in this benchmark: the
  nodes keep their weights while the state does not change, so repeated
  Jacobian products at one state reuse them, while the compiled
  derivative recomputes the weights and their derivatives every time. At a
  fixed state (Krylov iterations of one Newton step) the node's caching
  wins; when the state changes every call (time stepping, tangent linear
  models) the compiled derivative does. This bears on the N.6 default.
- A derivative in an input that another input of the node also reads
  (`MassFluxRatio::node(h, F, F)`, the flux as both the sign and the
  factor) stays node by node: the derivative nodes are per input slot, and
  the lowering cannot tell which slot a read of the shared field came
  from. A derivative node per set of slots that share a form would lower
  (step 6).
- The Jacobians of the adjoint graphs (second derivatives) of these nodes
  are not generated (column by column, 9 to 73 s).

## Compiled evaluation as the default: the N.6 measurements (step 5e, third part)

`derivative_benchmark -part startup` measures, for the 41 graphs of the
operator table and the four shallow-water tendencies, the time to the
first result (build the graph, apply it once) node by node and compiled,
one application of each, and the number of applications after which the
compiled path has paid for its first result; the same for the tangent and
adjoint operators. It runs twice, with an empty kernel cache and with the
cache it filled (`results-step5e-n6.txt`; 2D, N = 128, one thread).

- **Cold cache.** The first compiled result takes 1.0 to 7.4 s (median
  1.9 s): compiling. The tangent and adjoint operators add 1.4 to 42 s
  (median 4.8 s; the wall kernels are the slowest). For the transport
  graphs and the tendencies, compiling pays for itself after 54 to 712
  evaluations (WENO5-Z interior product 123, the WENO5-Z shallow-water
  tendency 177, the TRiSK tendency 358), a few seconds of node-by-node
  evaluation. For cheap linear graphs (d, the diagonal star, W) it takes
  thousands to a hundred thousand evaluations: they are already fast node
  by node.
- **Warm cache.** The compiled first result is at most the node-by-node
  one for 32 of the 45 graphs, and pays for itself within three
  evaluations for all but the TRiSK operators, whose matrix stencils are
  built from the assembled matrices on the host at every graph build (W
  250 ms, Q 230 ms, the TRiSK tendency 444 ms: break-even 15 to 1441
  evaluations). Caching the stencils with the operator would remove that.
- **Per application**, compiled is faster for every graph but two: the
  WENO5 mass flux ratio, whose node keeps r while h and F do not change
  (0.03 ms against 0.48 ms; with r recomputed the node takes 0.63 ms),
  and the tangent and adjoint of a graph scaled by reductions (1.4 against
  0.34 ms: the forward reductions are recomputed in every derivative
  node). Both are step 6 items (buffering, sharing reductions).
- **Speed-ups** of one evaluation (warm): 1.1 to 3.6 for d, the stars and
  pointwise maps (10 for the Laplacian), 12 to 16 for the cup products, 5
  to 120 for the interior products and Lie derivatives, 1.6 to 9 for the
  TRiSK operators (not the ratio), 6 to 41 for the tendencies. Tangent
  plus adjoint: up to 160 (the centered interior product), slower only for
  the reduction graph.
- Whole passes: 642 s cold against 151 s warm, so about 11 s of compiling
  per graph with its tangent and adjoint.

What a global switch would cost: a C++ compiler and the DecLib headers at
run time (already needed to opt in), seconds of compiling the first time
each graph runs on a machine (then cached), and a test suite that compiles
every graph it builds unless the tests that do not check compiled
evaluation pin node-by-node evaluation. What it buys: every model that
time-steps or iterates more than a few hundred evaluations runs 5 to 40
times faster without asking for it.

## The schedule: inline or materialize (step 6a)

`benchmarks/schedule_benchmark` times graphs in which one node's value is
read at several offsets by the next, with that node inlined, materialized
and chosen by the cost model (`results-step6a.txt`; 2D 512², 3D 64³, one
thread).

- **Inlining everything was often the slower choice.** Until 6a every
  value that fit the halo was inlined. For an expensive value read at
  every neighbour that is 1.4 to 4.4 times slower than computing it once
  and storing it: e^u inside a Laplacian 7.3 against 2.3 ms in 2D and
  11.8 against 2.7 ms in 3D, the Laplacian of a Laplacian 2.4 against
  1.2 ms (3D 5.9 against 1.8), d of an upwind, MC or WENO3 flux 1.4 to
  1.8 times. Cheap linear values (d u inside the Laplacian, a centered
  flux in 2D) are faster inlined, by up to three times.
- **The cost model** compares weighted operation counts: the inlined
  evaluations (one per distinct read in each statement) against one
  evaluation per value plus 30 per value materialized. Selects weigh 8:
  the upwind flux has about as many arithmetic operations as the centered
  one, but its branch stops the row loop from vectorizing, and only that
  weight separates the two. With it the model's choice is within 3 % of
  the faster schedule in 17 of the 18 rows; the 3D centered flux, which it
  inlines, is 14 % slower than materialized.
- **Overrides compose along chains.** Inlining one node makes every value
  that holds it more expensive, so the cost model may split at the next
  reader instead; inlining a whole chain (as the halo test of
  `Kernels.GroupsInline...` does for the inner Laplacian) names each node.
- **Node kernels on demand.** The per-node kernels serve only the
  evaluations that keep every value. Compiling them only when one of
  those runs makes the cold first compiled result 0.47 to 0.91 times as
  long (median 0.69) and the derivative operators' 0.25 to 1.12 times
  (median 0.58); the break-even of the WENO5-Z tendency drops from 177 to
  99 evaluations (`results-step6a.txt`, second part).
- **Composites follow the process default.** Operators whose action is a
  composed operator of their own (the Lie derivative of a 1-form) build
  it with the process default, compiled since N.6, so a node-by-node
  outer graph still compiles that inner graph.  For the Lie derivative of a density that inner graph, compiled with
  the schedule, now runs in 0.98 ms against 1.63 ms for the outer
  compiled graph, which inlines the composite as one step
  (`ir::lower_subgraph`, where the cost model does not reach): the face
  values that the materialized schedule computes once are recomputed
  there. Buffering them is 6b.

## Rolling buffers (step 6b)

`benchmarks/schedule_benchmark` gained a buffer column, and the Lie
derivative and TRiSK PV flux rows of `benchmarks/derivative_benchmark`
were timed with the buffers switched off and on (`results-step6b.txt`;
one thread).

- **A buffer beats materializing when the value is read at few
  offsets.** d of a reconstructed flux reads each face value twice per
  axis: buffered, the 3D centered flux runs in 3.0 ms against 5.3 inlined
  and 5.3 materialized, the 2D upwind flux in 5.9 against 7.6
  materialized; for the MC and WENO3 fluxes buffering is 1 to 17 % faster
  than materializing. Values read at every neighbour by a cheap reader
  (e^u in a 3D Laplacian) are as fast materialized, and the cost model
  keeps the choice within about 10 % of the fastest column.
- **One loop nest per kernel.** Buffers filled per statement compute a
  value read by every component (the face values of the 1-form Lie
  derivative) once per component; with all owned statements in one nest
  they are computed once. Without that nest the 1-form Lie derivative was
  2.9 ms buffered, with it 2.1 ms.
- **Values inside a node.** The Lie derivative composites and the TRiSK
  PV flux keep their inner values as temporaries of the step, which the
  emitter buffers: the Lie derivative of a density 1.68 -> 0.98 ms, of a
  1-form 5.25 -> 2.11 ms (both now at or below their inner graphs compiled
  on their own), the WENO5 PV flux 1.69 -> 0.38 ms (its edge value was
  recomputed at each of W's ten column terms).
- **Ring along the last axis.** A tile of rows (2D) or planes (3D) fills
  its buffers one row or plane ahead, so only the first rows of a tile
  are computed twice: with 32 rows per tile in 2D and 8 x 16 in 3D the
  overhead is a few percent (`ir::buffer_overhead` = 1.1).
- **Not buffered yet.** The derivative graphs (gather adjoints and
  tangents) and the reductions they compute again are 6c; kernels without
  buffers still run one nest per statement (6d).

## Buffered gather adjoints (step 6c)

All 41 operator rows of `benchmarks/derivative_benchmark` were timed on
6b and on 6c (`results-step6c.txt`; one thread, N = 128).

- **One reverse sweep instead of one expansion per offset.** A gather
  adjoint used to expand the statement once for every offset it is read
  at, which recomputes the WENO weights of each face many times (WENO5-Z
  adjoint 33 evaluations, mixing ratio 268, and the nonlinear block
  weights did not compile at all). Taking the partials of each read in
  one reverse sweep and keeping them, times the cotangent, as temporaries
  brings the adjoints of the pencil extrusions to 2.7 to 6 evaluations
  (WENO5-Z 22 -> 3.4 ms, MP5 61 -> 5.3, mixing ratio 831 -> 9.9), the
  frozen extrusion and `frozen_apply()` to 7 to 8, and the Lie
  derivatives to 4.3 (density) and 9.8 (1-form).
- **Store when the reach passes the ghosts.** Buffered partials are read
  at the cotangent's offsets, so an adjoint whose expanded reach passes
  the ghost layers (WENO-Z5 with three ghosts, the block weights) computes
  the partials into storage first and gathers them after a ghost
  exchange. The block WENO5-Z adjoint, 16 evaluations node by node, is 8.6
  compiled; the block mixing ratio 41 -> 17. Storing costs memory traffic:
  the mass-flux ratio, whose node computes its own adjoint in 1.4 ms,
  takes 2.6 ms through six stored partials per face, the one row that got
  clearly slower.
- **Chain through a node's temporaries.** TriskQ's edge values and the
  Lie derivative composites already kept their inner values as
  temporaries (6b); differentiating through them instead of expanding them
  takes the WENO5 PV flux tangent from 11.6 to 3.0 evaluations and the
  APVM adjoint from 13 to 4.4, and the adjoint of cup(a ^ a) from 0.81 to
  0.03 ms.
- **Untaken branches must not poison sums.** The reverse sweep's adjoint
  of a select is the cotangent masked by the condition; multiplied by an
  infinite partial in the branch not taken (1/sqrt(0) in the APVM
  upwinding at a wall, the bounded mixing-ratio paths) it gave NaN.
  Products now push the factor into the nonzero branch, and sums of masked
  terms are multiplied only where nonzero. The test norm (`full_norm` in
  `tests/operator_contract.hpp`) clipped NaN to zero, so earlier tests
  could not have seen it; it now propagates NaN.
- **Not done.** At walls the WENO-Z5 adjoint in the density keeps its
  expanded exterior parts and stays node by node (12.7 ms, 10 evaluations);
  the offset reference and the directional WENO3 have approximate
  derivatives and stay node by node; the transposes of weighted blocks in
  the frozen node, the mixing ratio's adjoints in its nonlinear inputs and
  the limiters' transposes still run node by node.

## Interior boxes, uniform coefficients, loop nests (step 6d)

All 41 operator rows of `benchmarks/derivative_benchmark` were timed on
6c and on 6d (`results-step6d.txt`; one thread, N = 128).

- **The walls cost was branches and conditions, not arithmetic.** The
  extrusion at walls chooses each face's scheme by a branch on a class
  table and zeroes reads beyond the wall; in the interior both are
  constant. A second body for the interior box, with the tables' interior
  rows compiled in and the conditions and clamped loads dropped, takes the
  WENO5-Z interior product with walls from 1.21 to 0.65 ms (1.9 to 1.15
  times its periodic row) and its tangent from 4.9 to 2.7 ms. The MC row
  gains less (1.16 -> 1.01 ms): its own branches are data-dependent.
- **Uniform coefficients were per-point loads and divisions.** The
  extrusion divides by the cell measures at every sample; on a uniform
  grid they are one number per stratum. Read as run-time scalars, they are
  loaded and divided once: the fourth-order centered extrusion 0.44 ->
  0.086 ms, second order 0.076 -> 0.029, WENO5-Z 0.64 -> 0.56, the
  diagonal star 0.026 -> 0.019. The code names the scalar, not its value,
  so one kernel still serves every resolution.
- **pow(x, 3) cost as much as exp(x).** Small whole powers as products
  took the Laplacian plus u^3 + e^u u from 0.28 to 0.097 ms (it had been
  slower than its own tangent) and the skew Lie derivative from 0.28 to
  0.076 ms.
- **One loop nest without buffers does not pay.** Running all owned
  statements of a kernel in one nest (as kernels with buffers do) was
  within a few percent of one nest per statement on one and four threads:
  without values to share, the statements of different strata only share
  cache lines, which the per-statement nests already reuse. Not adopted.
- **Tiling across kernels is what the buffers do.** Within the ghost
  layers a chain is fused and its values buffered (6b); a chain that
  materializes because its reach passes the ghosts would need ghost layers
  as deep as the chain to be tiled. Left as a sequence of kernels.
- **Block assembly no longer lags.** The generated Jacobian assembly of
  the block WENO5-Z interior product takes 161 ms against 179 ms node by
  node (5c measured 1.25 times slower).

## Collocation stars as chains of kernels (step 7c)

`results-step7c.txt`: the collocation stars of order 4 on 1-forms, their
sparse matrices against the chain of generated kernels that a compiled
graph runs (one thread).

- **The chain wins on periodic grids and in 2D.** The Mass star on a
  uniform grid takes a third to a fifth of the time; the mapped and the
  cross-paired stars take 0.6 to 1.1 times that of their matrices.
- **In 3D with walls the matrices win**, by 1.2 to 2.6 times on 32^3 and
  64^3 cells. On host backends they stay the default there
  (`-declib_chains`), and step 8 cannot delete them before the wall rows
  are faster.
- **Compiling is the larger cost.** A cold first call takes 1 to 6 s on
  periodic 2D grids and up to 45 s for the cross-paired star in 3D with
  walls. Numbers that depend on the grid (powers of h, a constant metric)
  are run-time scalars, so another resolution reuses the kernels.
