# Extruded grids study: findings

Prototypes and checks written for `plans/TODO-extruded-grids.md`. Nothing
here is library code. PETSc 3.26.2 (the `petsc-cache` build), OpenMPI.

## 1. The layout of an extruded DMStag (`extruded_stag.c`)

An extruded grid is a column of `L` layers over every element of a base
`DMStag` of dimension 1, 2 or 3. Its points are tensor strata: a base
stratum of dimension `p` times a level (`q = 0`) or a layer (`q = 1`), with
`dof[p][q]` values. The prototype builds, with the public PETSc interface
only:

- the ghosted local layout (base elements in `DMStag` order, the layer
  innermost, all tensor strata of an element and layer together, ghost
  layers below and above the column),
- the global layout (the same order restricted to owned points that
  exist),
- the local-to-global map, from one helper `DMStag` whose `dof_p` is the
  size of a whole column over a base point of dimension `p`,
- the global-to-local scatter and its transpose.

It then fills the global vector with a number that names each global
point, scatters, and compares every local value (ghosts and periodic
images included), and checks that the transpose of a vector of ones counts
the copies. `run_layout.sh` runs base dimensions 1, 2, 3 on 1, 2 and 4
ranks, three base boundary patterns (all periodic, all walls, mixed),
periodic and walled columns, ghost widths 1 and 3, and four patterns of
values (every tensor stratum; only the cells of base dimension `m` lying
in levels, which are the horizontal faces in 2+1 D; a whole `m`-form;
uneven counts): **432 runs, all correct** (`results-layout.txt`).

Findings:

- One helper `DMStag` is enough, for every base dimension. No code is
  written per dimension, so 3+1 D costs the same as 1+1 D.
- The global vector has the helper's layout (same sizes and ownership
  ranges), which the prototype asserts.
- Inside a 3D `DMStag` element the canonical order of the strata is not by
  dimension: the edge along z comes after the xy face. The first version
  of the prototype assumed the order by dimension and failed in 3+1 D
  only. Slots must come from `DMStagGetLocationSlot()`.
- `DMStag` refuses local sizes smaller than the stencil width, so a test
  on 4 ranks with stencil width 2 needs at least 8 cells along a base
  axis that is split four ways.

## 2. A DM type registered from outside PETSc (`register_check.c`)

A `DM` type defined with `petsc/private/dmimpl.h` from the installed
PETSc, registered with `DMRegister()`, creates and destroys its objects
and vectors on 2 ranks (`results-register.txt`). So the extruded `DMStag`
can be compiled into DecLib++ until a PETSc release carries it.

## 3. The split calculus (`split_identities.py`)

On the product of a base complex and a column, in 1+1, 2+1 and 3+1 D,
with periodic and walled bases and columns, random data and random
positive cell lengths (`results-identities.txt`; every number is at
round-off):

- `d d = 0`, and the blocks of `d` are `d_base (x) 1` along the base axes
  and `(-1)^p 1 (x) d_column` along the column, `p` the base dimension of
  the cell, with the signs of `orientation.hpp` and the column as the last
  axis;
- the diagonal star of a product metric is
  `(-1)^(q (m - p)) star_base (x) star_column`, and
  `star star = (-1)^(k (n - k))`;
- the cubical cup product satisfies the Leibniz rule in four dimensions,
  and on bidegrees `(p, q)` and `(p', q')` it is the base cup times the
  column cup with the sign `(-1)^(q p')`.

No sign convention beyond `orientation.hpp` is needed.

## Not measured

Speed of the layout against `DMStag`, generated kernels with the column
innermost, matrices, GPUs. They are measurements of the plan's steps.
