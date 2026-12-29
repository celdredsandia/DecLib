# Plan: smaller and faster generated kernels

This file is a plan, not documentation. It is kept when the work is done,
marked finished at the top (Chris, 2026-12-13); the docs describe what was
built, and work still left moves to `TODO.md`.

Asked by Chris on 2026-12-26: "What can we do to address kernel size so
more operators can be compiled? What performance optimizations can be made
so far the compiled versions are faster?" The order of the steps below was
proposed with the measurements of section A and approved the same day.
Step 1 starts at once; the later steps run one at a time on Chris's go.

It continues `plans/TODO-stencil-dsl.md` (finished): every operator is
written as statements, from which `src/ir/` generates the kernels of its
action, derivatives, transposes and matrices. That plan made the kernels
exist; this one makes them small enough for every operator, quick enough
to compile, and as fast as the hardware allows.

Progress (section D):

- Step 1, folding, vector loops and the instruction set of the host
  (`tools/studies/stencil-dsl/results-vector-loops.txt`):
  - The sources of ten interior products (2D and 3D, periodic and between
    walls, with their derivatives) went from 73 to 37 MB, the largest from
    29 to 14 MB. Compiling takes as long as before.
  - Periodic WENO5-Z runs 2 to 2.4 times faster in 2D and 3D, its
    derivative in the form 1.6 to 2.2 times. Between walls in 2D the
    value gains 1.3 to 2.2 times, the derivative 1.5 to 2, the transpose 1.3
    to 2.7. On a small 3D grid between walls, where most points are beside a
    wall, 1.1 to 1.3 times: those wait for steps 2 and 3.
  - Two passes of GCC keep loops from vectorizing and are off
    (`-fno-tree-pre`, `-fno-thread-jumps`). Loops must not read what
    they captured through references, and the wall loops of a long kernel
    are functions of their own at `-O1`, so that the interior box
    keeps `-O3`.
  - Not vectorized: most loops beside interior boxes, whose wall classes are
    read from tables at every point.
- Step 2, one function per formula
  (`tools/studies/stencil-dsl/results-formulas.txt`):
  - The formulas are found by merging neighboring values as long as the pair
    repeats (byte-pair encoding on the graph of values), over all loops
    of a source, in place of comparing statements as B.4 planned: that finds
    parts that no statement names, and needs no wall classes in tables. A
    formula is called next to walls only; the main loops stay inline.
  - The WENO5-Z interior product with walls in 3D, its derivatives and
    transposes: a third of the source, the largest one 3.3 in place of 14 MB, and
    32 s in place of 82 s for everything the first time.
  - The largest kernel of the test suite has 17 MB (derivatives with smooth
    upwind switches in 3D). Long sources, and kernels, are cut into up to four
    files compiled at the same time: 27 s for that one with `-O3`, 18 s for
    the next, of 9 MB. The tests compile up to 20 MB now: all of them but a
    second derivative of the Lie derivative with bounds over blocks in 3D,
    on one of the wall layouts, whose graph then runs node by node.
  - A kernel with a long loop is no longer compiled at `-O1` as a whole, only
    that loop is. The transposed derivative with walls in 2D takes 7.8 in
    place of 10.2 ms.
  - Otherwise speed is unchanged on periodic grids and in 2D. In 3D with walls,
    where most points of a small grid call the functions, the value, the
    derivative in the velocity and its transpose are 6 to 18 % faster and
    the derivative in the form 3 % slower; its transpose is about 10 %
    slower, which step 3 rewrites.
  - Finding the formulas and writing the source twice takes 0.1 to 1.8 s for
    the sources above 1 MB, also when the kernel is in the cache.
- Step 3, transposes at walls and partials kept between applications
  (`tools/studies/stencil-dsl/results-wall-transposes.txt`), WENO5-Z in the
  density:
  - At a new state the transpose between walls takes 1.6 in place of 6.6 ms
    in 2D and 8.8 in place of 223 ms in 3D (32^3). That is 1.2 times the
    periodic time in 2D and 1.49 times on 64^3, within the 1.5 of
    section D; on 32^3, where most faces are next to a wall, it is 1.9.
  - Applied again at the same state it takes 0.21 ms in 2D and 2.1 ms in 3D
    between walls, 0.12 and 0.57 ms on periodic grids: the partials stay in
    storage, and only the gather runs.
  - The reason for the cost was another than A.2 first said, so B.5 was built
    differently (both corrected). No table of offsets was needed.
  - Kept partials cost one more stored value per face, for the sums over the
    grid; the storage of the others existed.
  - The formulas by class are used where they are not longer in all, or
    short. In second derivatives of limited reconstructions they would double
    the largest kernel, to 2.2 million operations.
  - Slower than the rest: with boundary data in 3D, 96 ms at a new state (241
    before) and 44 applied again. Most of that gathers the exterior values.
- Derivatives keep their partials too (after step 3;
  `tools/studies/stencil-dsl/results-kept-derivatives.txt`), WENO5-Z in the density:
  - Applied again at one state the derivative takes 0.16 in place of 1.5 ms
    between walls in 2D, 1.1 in place of 8.3 ms in 3D (32^3), 0.13 in place of 1.0
    and 0.86 in place of 3.1 ms on periodic grids. In the velocity it is 5 to 18
    times faster, and its transpose 13 to 17.
  - The first application at a state stores them (Chris, 2026-12-28), which costs
    0.8 to 1.7 times one direct application (up to twice with boundary data in 3D). The
    transpose in the velocity between walls in 3D is faster stored even once
    (3.0 against 8.1 ms on 32^3). Where every state sees one application,
    `-declib_keep_partials false` gives the direct kernels back.

- Step 4, shared divisions
  (`tools/studies/stencil-dsl/results-shared-divisions.txt`), WENO5-Z in the density:
  - The direct derivative runs 1.2 to 1.7 times faster in 2D and 3D, the
    value 1.15 to 1.2 times in 2D (0.24 ms periodic, 0.45 between walls); in
    3D the value stays within the noise. Storing derivatives and transposes at a
    new state gain 1.15 to 1.3 times.
  - Of the third column of A.2, the values and the derivatives are reached
    (0.24 for 0.23, 0.56 for 0.54, 0.45 for 0.50 and 0.70 for 0.78 ms). The
    transpose between walls takes 1.4 ms for 8.0, after step 3; the periodic one
    1.39 for 1.2, since it now stores its partials for the next application.
  - The generator shares only equal denominators and numbers. The compiler
    flags of that column also reorder sums, which is not done.
- Step 5, cached kernels found without their source:
  - With its kernels in the cache, `Contract.InteriorProducts1D` with compiled
    kernels takes 32 in place of 122 s. Writing the source to hash it was three
    quarters of such a test. `Contract.WedgeProducts`, whose sources are
    small, gains nothing (2.64 for 2.74 s).
  - Users gain the same at start-up, once per operator and dimension.

## A. What was measured

One core of an Intel Xeon (AVX-512), GCC, `main` with pull request #236.

### A.1 Size

- The kernels of the test suite: 1,654 sources, 1.9 MB on average, 214
  above 4 MB, the largest 15.9 MB. The tests leave out what is above 16 MB
  and users what is above 100 MB (`-declib_kernels_max_source`): the
  second derivatives of the limited reconstructions in 3D and the bounds
  over blocks, which then run through the host evaluator.
- **Dead code.** In the interior box of a statement the generator replaces
  the tables of wall classes by numbers and then writes the conditions on
  those numbers out. In the transposed derivative of the WENO5-Z interior
  product between walls, 2,000 of the 2,759 conditions of one loop compare
  two numbers. Folding constants, taking the known branch, and computing
  equal values once makes the sources of 31 kernels, sampled over all sizes,
  1.2 to 4.2 times smaller, and those of wall kernels typically 3 to 4 times.
- Folding does not shorten the compile (24.9 s against 24.5 s for one
  source of 4.5 MB): the compiler folds too, early.
- **Copies.** What is left are copies of the same formula. The 15.9 MB
  source holds about 230 WENO reconstructions of some 800 operations: one
  per wall class, axis, upwind side and point that reads the face.

### A.2 Speed

WENO5-Z interior product of a density, 128 x 128, in ms:

| | default flags | loops vectorized, sources folded | and divisions shared |
|---|---|---|---|
| periodic: value | 0.70 | 0.29 | 0.23 |
| periodic: derivative in the form | 1.47 | 0.89 | 0.54 |
| periodic: its transpose | 3.9 | 2.1 | 1.2 |
| walls: value | 0.91 | 0.62 | 0.50 |
| walls: derivative in the form | 2.6 | 1.4 | 0.78 |
| walls: its transpose | 13.4 | 9.7 | 8.0 |

- The loops of the generated kernels do not vectorize: GCC cannot rule out
  that an output overlaps an input, gives up after ten run-time checks, and
  keeps the branches of the upwind selects. Told that the iterations are
  independent (`#pragma GCC ivdep`), and that no operation traps
  (`-fno-trapping-math`), it vectorizes them.
- The instruction set of the host alone (`-march=native`) gains 15 to 25 %,
  and 512-bit vectors nothing over 256-bit ones.
- The third column let the compiler reorder arithmetic
  (`-freciprocal-math -fassociative-math -fno-signed-zeros`); results then
  differ in the last digits.
- The transposed derivative costs 3.4 times more between walls than on a
  periodic grid. Its first pass stores the partial derivatives of every
  face, 32 of them at walls against 6 on a periodic grid. (Corrected in step
  3:) the 26 more are not partials of other wall classes but those in the
  exterior values of the form, and copies of them. They are zero when
  the form has none, and are computed on every face all the same. Next to
  walls each face also computes the formulas of all wall classes.
- Assembled matrices hardly gain: their time goes to the insertion.

## B. What to build

### B.1 Folding while emitting

`Body` (`src/ir/emit.cpp`) turns the scalar DAG into code. It learns the
value of every item that is a constant after the interior tables are fixed:
operations on constants become constants, `1 * x`, `x + 0` and `x / 1`
become `x`, a select with a known condition becomes its branch (the other
one is not visited, so neither its loads nor its walls count), and two items
with the same operation on the same items become one. Every rewrite gives
the same floating-point result as the operation it replaces, except the
product with a zero weight, which the generator drops already.

### B.2 Vector loops

- The loops over a row are marked independent (a macro of the prologue, for
  GCC and Clang). They are: each iteration writes its own elements, and an
  output of a kernel is never one of its inputs.
- The points beside the interior box become two loops, one below and one
  above, in place of one loop that jumps over the box, so that rows next to
  walls vectorize too.
- Sums, maxima and minima over the grid are vectorized as reductions.
- The flags name what the code never relies on: `-fno-trapping-math`
  and `-fno-math-errno`.

### B.3 The instruction set of the host

`-march=native` joins the default flags of host kernels. The cache keys such
kernels by the instruction set (`KernelBuild::target`) already, so machines
that share a cache directory build their own. The tests keep generic flags:
CI saves its cache on one runner and restores it on another. Kernels linked
ahead of time are built with the application's own flags.

### B.4 One function per formula

A pass over the statements of a kernel finds expressions of the same shape,
equal up to the offsets of their reads, their constants and the entries of
their tables. A shape that occurs often enough and is large enough becomes
one function; each occurrence becomes a call with its offsets and
coefficients. The classes of a wall become rows of a table that the
one formula reads, as the hand-written block kernels do. What decides
between inlining and calling is the cost model of the schedule: vector loops
need the function inlined, so the main loop keeps few inlined calls and
the walls, where few points run, take the calls.

Source and compile time then grow with the number of formulas, not
with formulas times classes times reading points. Large sources are cut
into several files, compiled at the same time.

### B.5 Transposes from the partials of each face

The gather form of a transpose reads the stored partials of the faces
around a point. (Rewritten in step 3; the first version stored the partials by
their position in the stencil, for a cause that turned out to be another,
A.2.)

- **Passes by purpose.** The partials that only exterior values or boundary
  data need are stored by kernels of their own, which run only when the
  covector keeps such values.
- **A loop per wall class.** Along a wall the class of the faces is the same
  for whole rows. The generator writes a loop for each class with
  the formulas of that class only.
- **Partials without the covector.** The stored partial is that of the
  formula alone, and the gather multiplies by the covector. The partials
  then depend on the state only, and stay in storage until the state changes
  (asked by Chris, 2026-12-28). Every vector carries a counter of its
  changes, which tells. Sums over the grid that the partials need
  are kept too, and those that depend on the covector read stored partials.
- **The derivative as well** (Chris, 2026-12-28). The derivative of a formula
  is the sum of the same partials times the direction. The
  first application at a state stores them, and the next ones multiply.

### B.6 Divisions

Several quotients with one denominator (the weights of WENO divided by their
sum, and the derivatives of those) share one reciprocal, formed by the
generator and not by the compiler, so that every compiler gives the same
arithmetic. The results differ from today's by round-off.

## C. Left out

- 512-bit vectors by default: no gain measured.
- `-ffast-math`: it also assumes that no value is infinite or NaN, which the
  tests for non-finite values rely on.
- Tiling across kernels and shared loop nests: measured neutral in the
  stencil plan (sections G.7 and G.8).

## D. Order of work

Each step is one pull request with its tests, its measurements in this file
and its documentation (`docs/developer/stencil-representation.rst`).

1. **Fold, vectorize, compile for the host** (B.1 to B.3). Done when the
   transposed wall kernel of A.1 holds no condition on constants, the loops
   of the benchmark kernels vectorize, and the times are at or below
   the second column of A.2; 3D is measured as well.
2. **One function per formula** (B.4). Done when the kernels of the test
   suite that are above 16 MB today compile, among them the second
   derivatives of the limited reconstructions in 3D, and the
   slowest compile of the suite takes under a minute with `-O3`.
3. **Transposes at walls** (B.5). Done when a transposed derivative
   between walls costs at most 1.5 times the periodic one.
4. **Shared divisions** (B.6). Done when the times are at the third column
   of A.2 without the flags that reorder arithmetic.
5. **Cached kernels without their source.** An index of the kernel cache by a
   hash of the lowered program, so that a source is written on a miss only
   (asked for by Chris on 2026-12-29, for the test suite). Done when a warm run
   writes no source and finds the kernels that writing it would find.

## E. Decisions

1. Order of the steps: size first where it also gives speed, then the
   formulas, then the transposes (Chris, 2026-12-26).
2. Kernels are compiled for the host's instruction set by default (Chris,
   2026-12-26, as part of the first step).
3. Step 3 keeps the partials between applications at one state (Chris,
   2026-12-28).
4. The derivatives keep their partials as the transposes do, from the first
   application at a state on (Chris, 2026-12-28). Rejected: a direct kernel for
   the first applications and a storing one once a state repeats, which
   compiles two kernels.
5. The divisions are shared by the generator for every program it compiles, without
   an option: the results change by round-off once, and the same way with every
   compiler (step 4). Rejected: `-freciprocal-math`, which gives each compiler its own
   arithmetic.
6. The index is on by default and holds a digest of the generator's own sources, so
   a changed generator never finds the kernels of an older one (step 5).
   `-declib_kernels_index verify` writes the sources all the same and compares.
