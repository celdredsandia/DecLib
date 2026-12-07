# Plan: shifted-dual wall layout and symmetric 4/2, 6/2 closures for the high-order Hodge stars

This file is a plan, not documentation. It describes what to change, how
the changes build on the code that exists now, how they are tested and
documented, and which questions need a decision (section H). When the work
is done this file is deleted and the matching item of `TODO.md` is removed
or narrowed.

Scope, as requested: build into the library the result of the 1D study in
`tools/studies/sbp-wall-closures/` (`FINDINGS.md`, section "Moved near-wall
vertices"). That means a bounded-axis layout whose dual vertices next to
each wall are moved, symmetric positive definite wall closures for
`HodgeScheme::HighOrder` at orders 4 and 6 on that layout (wall rows second
order, interior rows 4th or 6th), and the extrusion and every other
position-aware kernel on the new layout.

Contents

- A. What the study established
- B. The layout
- C. Hodge star closures
- D. Extrusion and the other position-aware kernels
- E. Checkpoints, output, Python
- F. Tests
- G. Documentation and order of work
- H. Questions

---

## A. What the study established

- A symmetric 1D star factor `S` (interval integrals of one grid to point
  values on the other) whose rows are exact for constants satisfies
  `sum_i |I_i| (S U)_i = integral of u`. Rows exact to degree `q - 1` next
  to a wall therefore need the quadrature "nodes = target points, weights =
  source interval lengths" to be exact to degree `q - 1` there, with no end
  correction. More generally `mu^k . S mu^m = mu^m . S mu^k` gives one
  geometric condition per pair `k < m < q` per family. The primal-uniform
  and dual-uniform layouts fail at degree 1. That is why the current
  symmetric truncation is first order at walls.
- Moving the first two dual vertices of a primal-uniform axis to
  `c_0 = h/(2 sqrt 3) = 0.288675 h` and `c_1 = 1.669658 h` (and mirrored at
  the other wall) satisfies both families' degree-1 conditions. Primal
  vertices stay uniform, so primal cells keep width `h`. Only the dual
  vertices `c_0, c_1` and the dual cells `0, 1, 2` change: widths
  `0.288675 h`, `1.380983 h` and `0.830342 h` instead of `h/2, h, h`.
- On that geometry, symmetric positive definite blocks exist for both
  families. They keep the interior bandwidth, so no wider stencil is
  needed: order 4 has 3 wall rows with bandwidth 1, and order 6 has 4 wall
  rows with bandwidth 2 (checked while writing this plan). Orders 4 and 6
  use the same geometry.
- The wall vertex cell (primal vertex on the wall with its cut dual cell)
  stays decoupled (diagonal), as essential conditions need. Its row stays
  first order. Coupling it makes the closure infeasible.
- 1D Poisson, primal-hosted, N = 256:
  - Dirichlet: third order, error 3.0e-7, against second order and 3.0e-6
    for truncation.
  - Neumann: second order, about 3x smaller error than truncation (the
    wall vertex row).
- 6/3 was not reached (up to 12 moved vertices). It stays out of scope.
- A second geometry (move `c_0` and the primal vertex `x_1 = 0.85994 h`)
  gives about 2.7x smaller Poisson error but breaks the uniform primal grid
  (H.2).

## B. The layout

- **API.** Replace `RectilinearGeometry::Options::uniform`
  (`std::array<Complex, Dim>`) with
  `std::array<AxisLayout, Dim> layout`, where `AxisLayout` has three values:
  - `UniformPrimal`, the current default;
  - `UniformDual`, the current `Complex::Dual`;
  - `ShiftedDual`, the new layout.

  Name in H.1. It is ignored on periodic axes, like `uniform` now.
  `uniform_complex(axis)` becomes `layout(axis)`, and `AxisGrid::uniform`
  becomes `AxisGrid::layout`.
- **AxisGrid.**
  - `h = L / N` as for `UniformPrimal`.
  - `centre(i)` returns the moved positions for `i = 0, 1` and
    `N - 2, N - 1`, from two constants in `axis_grid.hpp`. They are written
    in closed form if step 1 finds one, else as literals to 17 digits.
  - `dual_width(i)` follows from `centre`.
  - `vertex`, `primal_width` and `cell_of` are unchanged from
    `UniformPrimal`.
  - Ghost layers mirror the interior across the wall, as for the other
    layouts. The mirror then holds the moved dual vertices too.
  - A new predicate `AxisGrid::irregular()` is true for `UniformDual` and
    `ShiftedDual`. Kernels that now test `dual_uniform()` to switch to
    position-aware weights test `irregular()` instead (D). `dual_uniform()`
    stays for the code that is specific to the `3h/2` cells.
- **Geometry.**
  - `measure`, `coordinates` and `de_rham` follow from AxisGrid, as they
    already do for the dual-uniform layout.
  - `dual_placement()` keeps reporting Circumcentric. Its documentation
    names the exceptions, as it does for `UniformDual`.
  - The minimum number of cells on a `ShiftedDual` axis is 6, so the four
    moved dual vertices keep their order. `create` throws `Error` below
    that.
- **Diagonal star.** It works unchanged on the new measures. Step 2
  measures its Poisson rates on the layout, expected second order.

## C. Hodge star closures

- **Where.** `src/stag/hodge_high_order` already builds per-axis 1D tables
  by global index (`AxisFamily`, `regular(i)`, truncation). A `ShiftedDual`
  axis gets a third branch: the wall rows of each family get the closure
  block, the wall vertex cell stays diagonal, and interior rows use the
  uniform stencil. The tensor product, Pam/Full variants, the inverse
  direction (`sign * inverse(range star)` with GMRES + Jacobi) and
  `sparse_from` are unchanged.
- **Blocks.** One block per (order, family) at the low wall, mirrored for
  the high wall. The families are primal-type (primal intervals to dual
  points) and vertex-type (dual intervals to primal vertices), the same two
  as in the study. Each block is a few numbers: 3 rows of bandwidth 1 at
  order 4, 4 rows of bandwidth 2 at order 6, plus the interior entries they
  meet by symmetry. Recommended source: precomputed tables, generated by a
  script (`tools/generate_hodge_closures.py`, from the study code) and
  pasted into `hodge_high_order.cpp` with the script's command line, rather
  than a dense least-squares solve at setup (H.3). The blocks are chosen
  closest to the truncated block among the exact ones, as in the study.
  Step 1 checks whether a better rule (smallest leading error constant,
  largest smallest eigenvalue) changes the Poisson errors enough to matter.
- **Other layouts.** `UniformPrimal` and `UniformDual` axes keep the
  symmetric truncation (H.5). Periodic axes are unchanged.
- **Stencil width and grid size.** Bandwidth equals the interior radius, so
  `check_high_order` keeps its stencil-width rule. It also checks that
  every `ShiftedDual` axis is long enough that the two wall blocks and an
  interior row fit: at least 10 cells at order 4 and 12 at order 6, from
  `2 * (rows + radius) + 2`. It throws `TypeError` otherwise.

## D. Extrusion and the other position-aware kernels

The dual-uniform work (rectilinear step 3) already made these kernels read
positions from AxisGrid through `moment_weights` near walls:

- interior product reconstructions in `src/stag/interior.cpp`;
- `derived.cpp` (4th-order face density);
- `velocity_gradient.cpp`;
- `proxy.cpp`;
- the de Rham maps.

For `ShiftedDual` they switch on `irregular()`. The cells whose positions
differ are the dual vertices `c_0, c_1` and dual cells `0`-`2`, where
dual-uniform changes the primal wall cell, so the index ranges that use
positional weights are set per layout. The code specific to the `3h/2` cell
is not reused: the cut-cell exterior read and the "x2 undoes whole_factor"
shift. On `ShiftedDual`, the cut dual cell at the wall has width `c_0`.
Expected rates are the same as on the primal-uniform layout, and step 2
measures them. The accepted limits of the dual-uniform layout listed in
`TODO.md` are re-checked here and recorded per layout.

## E. Checkpoints, output, Python

- **Checkpoint.** The per-axis `"uniform"` attribute (`"primal"` /
  `"dual"`) gains the value `"shifted_dual"`. Format version stays 2.
  Older readers reject the unknown value with a clear error, which step 2
  checks (H.6). Files from older writers still load.
- **XDMF / declib.post.** Any non-uniform axis already writes a RectMesh
  with explicit vertex arrays (dual-uniform does), so `ShiftedDual` needs
  only the layout value. `declib.post` reads positions from the file and
  needs no change beyond accepting the value.
- **Python.**
  - `RectilinearGeometry(..., layout=[...])` takes strings or an
    `AxisLayout` enum, replacing `uniform=`.
  - `HodgeOptions` is unchanged.
  - Docstrings say which layouts give closures and which give truncation.

## F. Tests

- **Grid kinds.** `test::grid_kinds` gets a fourth kind, bounded
  shifted-dual, so every existing operator test (d, stars, pairings,
  extrusion, Lie, proxy, checkpoints) runs on it in 1D-3D, on both
  mappings and orientations, and on 1/2/4 ranks. Grids keep at least 12
  cells on shifted-dual axes (C). The Python `grid_kinds` fixtures get the
  same kind.
- **Star.** In `tests/test_hodge_star.cpp`:
  - StarStarIsSign, MassIsSymmetricPositive and CodifferentialIsAdjointOfD
    on the new layout, at orders 4 and 6, both variants and every
    `sparse_from`.
  - A new BoundedClosureConvergence test: interior max rate > 3.7 (order 4)
    or > 5.5 (order 6), and wall rows max rate > 1.7, excluding the wall
    vertex rows. Those rows are checked separately at > 0.9.
  - BoundedPoisson on the layout: Dirichlet rate > 2.7 at orders 4 and 6,
    with an error bound. Neumann rate > 1.8. Diagonal star rate > 1.8.
- **Tables.** A unit test checks that each table row is exact for
  polynomials to its degree on the layout's geometry and that the blocks
  are symmetric, so a mistyped constant fails at once.
- **Contract.** `Contract.HighOrderHodgeStars` covers the new grid kind
  through `grid_kinds`.

## G. Documentation and order of work

Docs:

- `structured-grids.rst`: the layout, with a diagram from
  `make_figures.py` (primal/dual vertices next to the wall for the three
  layouts).
- `linear-operators.rst` "High-order Hodge stars": walls by layout, the
  accuracy table with measured rates, and the Neumann limit.
- `boundary-conditions.rst`: one line on why the wall vertex stays
  decoupled.
- README status list, `docs/developer/testing.rst`, `TODO.md` (SBP item
  narrowed to 6/3, Neumann and mapped grids).

Steps, each its own PR on Chris's go:

1. **Constants and tables (offline).**
   - Look for closed forms of `c_0, c_1` (the degree-1 conditions are
     polynomial).
   - Write `tools/generate_hodge_closures.py`, which emits the 1D blocks
     for orders 4 and 6 and both families.
   - Repeat the Poisson check in 2D (tensor product, Python) for 2D
     Dirichlet and the mixed primal/dual-hosted problems.
   - Settle the block selection rule (C).
   - No library change apart from the script.
2. **The layout.**
   - `AxisLayout`, AxisGrid, RectilinearGeometry, measures, de Rham.
   - Extrusion and the other position-aware kernels (D).
   - Checkpoint, XDMF, `declib.post`, Python.
   - The new grid kind in the tests.
   - `HodgeScheme::HighOrder` on the layout uses truncation until step 3.
   - Docs for the layout.
3. **Closures.**
   - Tables in `hodge_high_order`.
   - Star and Poisson tests (F).
   - Accuracy docs and the `TODO.md` update.
   - Delete this file.

## H. Questions

1. **Name and API.** Recommended: replace `Options::uniform` with
   `Options::layout` and `AxisLayout { UniformPrimal, UniformDual,
   ShiftedDual }`, with no compatibility alias (as `UniformGeometry` was
   removed). Alternative: keep `uniform` and add a separate per-axis flag
   for the shifted wall dual vertices.
2. **Which geometry.** Recommended: only the dual-moves geometry (primal
   grid uniform). Optional extra layout: one dual and one primal vertex
   moved, with 2.7x smaller Poisson error but non-uniform primal cells at
   the wall.
3. **Closure source.** Recommended: precomputed tables from a checked-in
   generator script. Alternative: solve the small constrained least-squares
   problem at setup in C++, which is more general (e.g. for other
   positions) but adds a dense solver to the kernel setup.
4. **Selection rule** for the free block entries. Recommended: decide in
   step 1 from the 2D Poisson errors. The default is closest to truncation,
   as in the study.
5. **Other layouts keep truncation.** Recommended: yes, and the docs point
   users who need 3rd-order Poisson to `ShiftedDual`.
6. **Checkpoint format.** Recommended: a new value of the existing
   attribute at format version 2. Alternative: bump to 3, but v3 is
   reserved for the no-repeated-periodic-plane TODO.
7. **Default layout** stays `UniformPrimal`. Recommended: yes.
8. **Neumann limit** (wall vertex row first order, Neumann Poisson second
   order) is accepted and documented. Recommended: yes. A fix would need a
   different treatment of the cut dual cell, which is future research in
   `TODO.md`.
