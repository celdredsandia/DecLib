# Plan: shifted wall layouts and symmetric 4/2, 6/2 closures for the high-order Hodge stars

This file is a plan, not documentation. It describes what to change, how
the changes build on the code that exists now, how they are tested and
documented, and the questions Chris decided in review on 2026-12-07
(section H, with his answers). When the work
is done this file is deleted and the matching item of `TODO.md` is removed
or narrowed.

Scope, as requested: build into the library the result of the 1D study in
`tools/studies/sbp-wall-closures/` (`FINDINGS.md`, section "Moved near-wall
vertices"). That means two bounded-axis layouts whose vertices next to
each wall are moved (dual only, or dual and primal), symmetric positive
definite wall closures for `HodgeScheme::HighOrder` at orders 4 and 6 on
them (wall rows second order, interior rows 4th or 6th), and the extrusion
and every other position-aware kernel on the new layouts.

Contents

- A. What the study established
- B. The layout
- C. Hodge star closures
- D. Extrusion and the other position-aware kernels
- E. Checkpoints, output, Python
- F. Tests
- G. Documentation and order of work
- H. Decisions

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
  gives about 2.7x smaller Poisson error but breaks the uniform primal grid.
  Both geometries ship (H.2).

## B. The layout

- **API.** Replace `RectilinearGeometry::Options::uniform`
  (`std::array<Complex, Dim>`) with
  `std::array<AxisLayout, Dim> layout` (H.1), where `AxisLayout` has four
  values:
  - `UniformPrimal`, the current default;
  - `UniformDual`, the current `Complex::Dual`;
  - `ShiftedDual`: primal grid uniform, `c_0` and `c_1` moved;
  - `ShiftedBoth`: `c_0` and the primal vertex `x_1` moved (and mirrored).

  It is ignored on periodic axes, like `uniform` now.
  `uniform_complex(axis)` becomes `layout(axis)`, and `AxisGrid::uniform`
  becomes `AxisGrid::layout`.
- **AxisGrid.**
  - `h = L / N` as for `UniformPrimal` on both shifted layouts.
  - `centre(i)` returns the moved positions (`i = 0, 1` and `N - 2, N - 1`
    on `ShiftedDual`, `i = 0` and `N - 1` on `ShiftedBoth`), and on
    `ShiftedBoth` `vertex(i)` returns the moved `x_1` and `x_{N-1}`. The
    constants live in `axis_grid.hpp` in closed form (step 1):
    `c_0 = sqrt(3)/6 h` on both layouts, `c_1 = (47/24 - sqrt(3)/6) h` on
    `ShiftedDual`, `x_1 = 25 (9 + sqrt(3)) / 312 h` on `ShiftedBoth`.
  - `dual_width(i)`, `primal_width(i)` and `cell_of` follow from the
    positions. On `ShiftedDual`, `vertex`, `primal_width` and `cell_of` are
    unchanged from `UniformPrimal`.
  - Ghost layers mirror the interior across the wall, as for the other
    layouts. The mirror then holds the moved dual vertices too.
  - A new predicate `AxisGrid::irregular()` is true for `UniformDual`,
    `ShiftedDual` and `ShiftedBoth`. Kernels that now test
    `dual_uniform()` to switch to position-aware weights test `irregular()`
    instead (D). `dual_uniform()`
    stays for the code that is specific to the `3h/2` cells.
- **Geometry.**
  - `measure`, `coordinates` and `de_rham` follow from AxisGrid, as they
    already do for the dual-uniform layout.
  - `dual_placement()` keeps reporting Circumcentric. Its documentation
    names the exceptions, as it does for `UniformDual`.
  - The minimum number of cells on a shifted axis is 6, so the moved
    vertices at the two walls keep their order. `create` throws `Error` below
    that.
- **Diagonal star.** It works unchanged on the new measures. Step 2
  measures its Poisson rates on both shifted layouts, expected second order.

## C. Hodge star closures

- **Where.** `src/stag/hodge_high_order` already builds per-axis 1D tables
  by global index (`AxisFamily`, `regular(i)`, truncation). A shifted axis
  gets a third branch: the wall rows of each family get the closure
  block, the wall vertex cell stays diagonal, and interior rows use the
  uniform stencil. The tensor product, Pam/Full variants, the inverse
  direction (`sign * inverse(range star)` with GMRES + Jacobi) and
  `sparse_from` are unchanged.
- **Blocks.** One block per (layout, order, family) at the low wall,
  mirrored for the high wall; `ShiftedDual` and `ShiftedBoth` each get
  their own tables. The families are primal-type (primal intervals to dual
  points) and vertex-type (dual intervals to primal vertices), the same two
  as in the study. Each block is a few numbers: 3 rows of bandwidth 1 at
  order 4, 4 rows of bandwidth 2 at order 6, plus the interior entries they
  meet by symmetry. Source: precomputed tables for both shifted layouts,
  generated by a script (`tools/generate_hodge_closures.py`, from the study
  code) and pasted into `hodge_high_order.cpp` with the script's command
  line, not a solve at setup (H.3). The rule that picks the free block
  entries is decided in step 1 from 2D Poisson errors (H.4). The candidates
  are: closest to the truncated block (the study's rule), smallest leading
  error constant, and largest smallest eigenvalue.
- **Other layouts.** `UniformPrimal` and `UniformDual` axes keep the
  symmetric truncation (H.5). Periodic axes are unchanged.
- **Stencil width and grid size.** Bandwidth equals the interior radius, so
  `check_high_order` keeps its stencil-width rule. It also checks that
  every shifted axis is long enough that the two wall blocks and an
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

For the shifted layouts they switch on `irregular()`. The cells whose
positions differ are the dual vertices `c_0, c_1` and dual cells `0`-`2` on
`ShiftedDual`, and `c_0`, `x_1`, dual cells `0`-`1` and primal cells `0`-`1`
on `ShiftedBoth`, where dual-uniform changes the primal wall cell, so the index ranges that use
positional weights are set per layout. The code specific to the `3h/2` cell
is not reused: the cut-cell exterior read and the "x2 undoes whole_factor"
shift. On the shifted layouts, the cut dual cell at the wall has width
`c_0`.
Expected rates are the same as on the primal-uniform layout, and step 2
measures them. The accepted limits of the dual-uniform layout listed in
`TODO.md` are re-checked here and recorded per layout.

## E. Checkpoints, output, Python

- **Checkpoint.** The per-axis `"uniform"` attribute (`"primal"` /
  `"dual"`) gains the values `"shifted_dual"` and `"shifted_both"`. Format version stays 2.
  Older readers reject the unknown value with a clear error, which step 2
  checks (H.6). Files from older writers still load.
- **XDMF / declib.post.** Any non-uniform axis already writes a RectMesh
  with explicit vertex arrays (dual-uniform does), so the shifted layouts
  need only the layout values. `declib.post` reads positions from the file and
  needs no change beyond accepting the value.
- **Python.**
  - `RectilinearGeometry(..., layout=[...])` takes strings or an
    `AxisLayout` enum, replacing `uniform=`.
  - `HodgeOptions` is unchanged.
  - Docstrings say which layouts give closures and which give truncation.

## F. Tests

- **Grid kinds.** `test::grid_kinds` gets two more kinds, bounded
  shifted-dual and bounded shifted-both, so every existing operator test (d, stars, pairings,
  extrusion, Lie, proxy, checkpoints) runs on it in 1D-3D, on both
  mappings and orientations, and on 1/2/4 ranks. Grids keep at least 12
  cells on shifted axes (C). The Python `grid_kinds` fixtures get the
  same kinds.
- **Star.** In `tests/test_hodge_star.cpp`:
  - StarStarIsSign, MassIsSymmetricPositive and CodifferentialIsAdjointOfD
    on both shifted layouts, at orders 4 and 6, both variants and every
    `sparse_from`.
  - A new BoundedClosureConvergence test: interior max rate > 3.7 (order 4)
    or > 5.5 (order 6), and wall rows max rate > 1.7, excluding the wall
    vertex rows. Those rows are checked separately at > 0.9.
  - BoundedPoisson on both shifted layouts: primal-hosted Dirichlet rate
    > 2.7 at orders 4 and 6, with an error bound; dual-hosted Dirichlet and
    primal-hosted Neumann rate > 1.8 with an error bound below truncation's
    (step 1: both meet the decoupled wall vertex row, so they stay second
    order). Diagonal star rate > 1.8.
- **Tables.** A unit test checks that each table row is exact for
  polynomials to its degree on the layout's geometry and that the blocks
  are symmetric, so a mistyped constant fails at once.
- **Contract.** `Contract.HighOrderHodgeStars` covers the new grid kind
  through `grid_kinds`.

## G. Documentation and order of work

Docs:

- `structured-grids.rst`: the layout, with a diagram from
  `make_figures.py` (primal/dual vertices next to the wall for the four
  layouts).
- `linear-operators.rst` "High-order Hodge stars": walls by layout, the
  accuracy table with measured rates, and the Neumann limit.
- `boundary-conditions.rst`: one line on why the wall vertex stays
  decoupled.
- README status list, `docs/developer/testing.rst`, `TODO.md` (SBP item
  narrowed to 6/3, Neumann and mapped grids).

Steps, each its own PR on Chris's go:

1. **Constants and tables (offline).**
   - Look for closed forms of the moved positions of both shifted layouts
     (the degree-1 conditions are polynomial).
   - Write `tools/generate_hodge_closures.py`, which emits the 1D blocks
     for both shifted layouts, orders 4 and 6 and both families.
   - Repeat the Poisson check in 2D (tensor product, Python) for 2D
     Dirichlet and the mixed primal/dual-hosted problems.
   - Pick the block selection rule from the 2D Poisson errors (C, H.4).
   - No library change apart from the script.
   - Done (results in `tools/studies/sbp-wall-closures/FINDINGS.md`,
     "Step 1"): closed forms found; all 16 tables (two layouts, orders 4
     and 6, the four factors) are symmetric positive definite and exact to
     degree 1 at the walls; 2D primal-hosted Dirichlet Poisson is third
     order (about 5x smaller error than truncation on `ShiftedDual`, 13x on
     `ShiftedBoth`); dual-hosted Dirichlet stays second order (3x
     smaller); rule `error`.
2. **The layout.**
   - `AxisLayout`, AxisGrid, RectilinearGeometry, measures, de Rham.
   - Extrusion and the other position-aware kernels (D).
   - Checkpoint, XDMF, `declib.post`, Python.
   - The two new grid kinds in the tests.
   - `HodgeScheme::HighOrder` on the shifted layouts uses truncation until
     step 3.
   - Docs for the layouts.
   - Done (PR for this step): `AxisLayout` replaces `Options::uniform`
     everywhere (no alias); checkpoint values `shifted_dual` and
     `shifted_both` at format version 2, unknown values reported by the C++
     and `declib.post` readers. Measured on the shifted layouts: the
     diagonal-star Poisson problem is second order at full rate (no
     approach from below, unlike uniform dual cells); truncated high-order
     stars are first order in the max norm at the walls, like on the
     uniform layouts (pre-asymptotic on the coarse test grids); centered
     and WENO5 extrusion keep their rates; WENO3 approaches first order
     from below for `k >= 1` (0.67, 0.86, 0.93 from 64 to 512 cells in 1D,
     dual-hosted); upwind's Lie derivative of primal-hosted `k`-forms,
     `k >= 1`, has the bounded wall error of uniform dual cells on
     `ShiftedBoth` (its primal cells next to the wall are 0.86h and 1.14h
     wide) and is first order on `ShiftedDual`.
3. **Closures.**
   - Tables in `hodge_high_order`.
   - Star and Poisson tests (F).
   - Accuracy docs and the `TODO.md` update.
   - Delete this file.

## H. Decisions

Chris decided every question in review on 2026-12-07:

1. **Name and API: accepted.** `Options::uniform` is replaced by
   `Options::layout` with `AxisLayout`, with no compatibility alias (as
   `UniformGeometry` was removed).
2. **Which geometry: both.** `ShiftedDual` (dual moves only, primal grid
   uniform) and `ShiftedBoth` (one dual and one primal vertex moved, about
   2.7x smaller Poisson error, non-uniform primal cells at the wall).
3. **Closure source: precomputed tables** for both shifted layouts, from a
   checked-in generator script. No solve at setup.
4. **Selection rule** for the free block entries: decided in step 1 from
   the 2D Poisson errors: `error` (smallest residual for degrees 2..p-1 in
   the block rows). The two rules differ by under 10%; `error` converges
   closer to third order. Largest smallest eigenvalue is not a rule (the
   search runs away).
5. **Other layouts keep truncation: yes.** The docs point users who need
   3rd-order Poisson to the shifted layouts.
6. **Checkpoint format: yes**, new values of the existing attribute at
   format version 2. v3 stays reserved for the no-repeated-periodic-plane
   TODO.
7. **Default layout** stays `UniformPrimal`: yes.
8. **Neumann limit: yes, deferred.** The first-order wall vertex row and
   second-order Neumann Poisson are accepted and documented. A fix
   (different treatment of the cut dual cell) is future research in
   `TODO.md`.
