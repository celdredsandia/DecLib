# Plan: a summation-by-parts variant of the high-order Hodge star (4/2 and 6/3 at walls)

This file is a plan, not documentation. It describes what to add, how it
builds on the code that exists now, how it is tested and documented, and
the questions Chris decided in review on 2026-12-08 (section H, with his
answers). Step 1 is done (section I has what it found and what it changes
for steps 2 and 3). When the work is done this file is deleted and the matching
item of `TODO.md` is removed or narrowed.

Scope, as requested: use the norm weights of staggered summation-by-parts
(SBP) operators to give `HodgeScheme::HighOrder` wall accuracy of half the
interior order, 4/2 and 6/3, on rectilinear grids. The study in
`tools/studies/sbp-norm-star/` shows this works, as a new variant next to
`Pam` and `Full` and not as new closure tables for them. Mapped
(curvilinear) grids are out of scope.

Contents

- A. What the study established
- B. The star
- C. What its dual cochains are
- D. Library changes
- E. Boundary data and the boundary star
- F. Tests
- G. Documentation and order of work
- H. Decisions

---

## A. What the study established

`tools/studies/sbp-norm-star/FINDINGS.md` has the construction and the
numbers. In short:

- Staggered SBP operators exist on the plain `UniformPrimal` layout, with
  no moved vertices: interior order 4 with wall order 2 (a block of 3
  points by 4 nodes, unique), and interior order 6 with wall order 3 (5 by
  7, four free parameters). All norm weights are positive.
- They exist on `UniformDual` too, with blocks of the same sizes. There
  the order-6 block with the smallest residual has a negative node
  weight, so the free parameters must also keep the weights positive; a
  linear program shows that is possible (largest smallest weight 0.33).
  Poisson converges at the same rates as on `UniformPrimal`.
- Written with the exact `d` factored out, they are two one-dimensional
  star factors: a diagonal one at the vertices (the node norm `Hn`) and a
  banded symmetric positive definite one on the edges (`A = S^T Hc S`).
- Poisson for 0-forms converges at third order (4/2) and fourth order
  (6/3), with Dirichlet and with Neumann data, in 1D and as a tensor
  product in 2D. The current closures reach third order only with
  Dirichlet data on the shifted layouts, and second order with Neumann
  data or dual-hosted unknowns.
- The price is in section C: the stars are not consistent as maps between
  cell integrals, so the dual cochains of this variant are norm-weighted
  values.

`TODO.md` records that 6/3 was not reached by moving vertices. This variant
reaches it by a different route, and that item stays true for `Pam` and
`Full`.

## B. The star

Per axis there are two factors, in the units of the axis (spacing `h`):

- **Vertex factor** `N = diag(Hn)`, for an axis the primal cell does not
  span (primal vertex, dual interval). In the interior `Hn = h`; next to a
  wall the SBP weights replace the dual cell lengths, for example
  `h (17/48, 59/48, 43/48, 49/48)` for the minimal order-4 block on
  `UniformPrimal` (the library uses a larger, less stiff block; section
  I). Each layout has its own weights.
- **Edge factor** `A = S^T Hc S`, for an axis the primal cell spans (primal
  interval, dual point). `S` maps edge integrals to point values at the
  dual vertices and the two wall points, `Hc` is the point norm. In the
  interior `S` is the deconvolution stencil of `Pam` divided by `h`, so
  `A` is that stencil applied twice: 5 points at order 4, 9 at order 6.

The star of primal `k`-forms on cells spanning the axes `T` is the tensor
product, with the pairing sign of `orientation.hpp`:

    star = s_T * (product over a in T of A_a) * (product over a not in T of N_a)

It is symmetric positive definite up to the sign. The dual-sourced star of
the same pair is its exact inverse up to `(-1)^{k(n-k)}`, as for every
scheme, so the star-star identity, the symmetry of the inner product and
the adjointness of the codifferential hold exactly. In addition the
discrete Gauss theorem holds with the exact boundary term, which is the
SBP property.

Relation to what exists:

- Order 2 of this family is the diagonal star (`Hn = h (1/2, 1, ...)`).
- On periodic axes the variant is the interior stencil alone. It differs
  from `Pam` and `Full`: the vertex factor is diagonal and the edge factor
  is the `Pam` deconvolution applied twice. The Laplacian of 0-forms is
  the same as the SBP one and needs no solve.
- `Pam` and `Full` keep their meaning and their closures.

## C. What its dual cochains are

This is the cost, and it shapes the tests and the documentation.

- The star is not a consistent map from cell integrals to cell integrals.
  The edge factor applied to exact edge integrals matches the point values
  at the dual vertices to second order in the interior and first order
  next to a wall. The vertex factor at the wall vertex is, for example,
  `17/48 h u` (minimal order-4 block) against the half-cell integral
  `h u / 2`. The accuracy is in the
  composite operators (gradient, divergence, Laplacian) and in the
  quadrature sense.
- So a dual cochain of this variant is a norm-weighted value: the star of
  the primal reduction of the Hodge dual. Primal cochains stay true cell
  integrals.
- Measured (dual-hosted Poisson in 1D): with de Rham data on the dual grid
  the solution is first order in the max norm; with norm-weighted data it
  is third or fourth order, compared with norm-weighted values.

Consequences for the library:

- Primal-hosted problems need nothing new: data are de Rham maps, results
  are cell integrals.
- Dual-hosted data must be reduced as `star(de_rham(Hodge dual))`, and
  dual-hosted results read through the inverse star. A helper does the
  reduction (section D, H.5).
- Operators that read dual-hosted cochains as cell integrals (extrusion
  and the Lie derivative on dual-hosted forms, `declib.post` proxies of
  dual-hosted fields) see a first-order mismatch at walls when the field
  came from this star. There is no guard, only documentation (H.9).

## D. Library changes

- **API.** `HighOrderVariant::Sbp` (H.1; `Sbp` in the casing of `Pam` and
  `Full`), chosen with
  `HodgeOptions::high_order(order, HighOrderVariant::Sbp)`, orders 4 and 6.
  Python mirror `HighOrderVariant.SBP`.
- **Sparse direction.** The primal-sourced star is the sparse one.
  `sparse_from` set to `Complex::Dual` throws `TypeError` for this variant.
  A dual-sourced star whose primal partner cells are vertices is the
  inverse of a diagonal matrix, so it is applied directly and reports
  `is_sparse()`.
- **Tables.** Our own generator script `tools/generate_sbp_star.py`, grown
  from `stag_sbp.py`, writes the wall rows of `Hn` and of `A` for both
  layouts and orders 4 and 6 into a generated header, as
  `generate_hodge_closures.py` does (H.2, H.3):
  `python3 tools/generate_sbp_star.py --cpp > src/stag/hodge_sbp_tables.hpp`
  (`detail::sbp_table(layout, order)`). Every entry solves the SBP
  conditions exactly (rational arithmetic).
- **Kernel.** `src/stag/hodge_high_order.cpp` already applies a tensor
  product of per-axis tables indexed by global position, with a radius per
  axis. The variant adds a branch that fills the tables with the full
  factors (`A` with its wall radius on spanned axes, `Hn` with radius 0 on
  the others) and skips the measure scalings, since the factors carry the
  lengths. Apply, transpose (the factors are symmetric) and assembly reuse
  the existing code (H.6).
- **Inverse.** The inverse direction is `sign * inverse`, a Krylov solve
  (H.7), preconditioned with PETSc's ILU of the assembled stencil (step 2:
  the diagonal star does not converge on the wide wall rows; section J).
- **Dual reduction helper** (H.5). A function that fills a dual-hosted
  form with the norm-weighted reduction of a `FormFunction`: the de Rham
  map of the Hodge dual on the primal partner space, followed by the star
  built with the given options. It works for every scheme (for a star
  that is consistent between cell integrals it agrees with the dual de
  Rham map to the order of the star), so it takes `HodgeOptions` and is
  not tied to this variant. The name and where it lives (a free function
  next to `HodgeStar`, with a Python mirror) are settled in step 3.
- **Checks at build time** (`check_high_order`): every bounded axis is
  `UniformPrimal` or `UniformDual` (H.4), and the shifted layouts throw;
  the topology stencil width is at least the wall radius of the edge
  factor (3 at order 4; 5 on `UniformPrimal` and 7 on `UniformDual` at
  order 6; section I);
  every bounded axis has enough cells for two wall
  blocks and an interior row: 10 at order 4, 14 (`UniformPrimal`) and 18
  (`UniformDual`) at order 6 (`SbpTable::min_cells`). Each
  failure throws `TypeError`. Materials are not supported, as for the
  other variants.
- **Anisotropy.** Each axis uses its own `h`, as now.

## E. Boundary data and the boundary star

- Essential conditions need nothing new. The vertex factor is diagonal, so
  wall vertex cells are decoupled by construction.
- Natural data enter through the extended dual boundary cells, as now. In
  2D the study weights the wall flux by the node norm along the wall. In
  library terms the natural data of this variant are the boundary star of
  the primal boundary reduction, with the boundary star built from the
  tangential factors (`A` and `N` of the axes in the wall).
- So the variant needs a high-order `BoundaryHodgeStar` of the same kind,
  which does not exist for any high-order variant yet (H.8). Without it,
  de Rham natural data differ from the norm-weighted ones near corners
  and Neumann problems in 2D and 3D lose the order there.

## F. Tests

- **Identities** (`tests/test_hodge_star.cpp`, 1 to 3 dimensions, both
  mappings, periodic and bounded): symmetry and positivity,
  star-star `= (-1)^{k(n-k)}`, adjoint codifferential, apply against
  assemble against shell, the exact discrete Gauss theorem with boundary
  terms.
- **Contract** (`tests/test_contract.cpp`): the variant joins
  `check_linear_contract`.
- **Tables**: the generated rows satisfy the SBP accuracy conditions to
  round-off (degree 2 at order 4, degree 3 at order 6), checked in C++
  from the tables.
- **Accuracy**: Poisson for 0-forms with Dirichlet and Neumann data, rates
  3 (order 4) and 4 (order 6) as in the study, and the Hodge Laplacian of
  1-forms, rate 3 at both orders (section I); the
  consistency of the star against the norm-weighted reduction; and the
  documented low rates against the de Rham map of the dual grid, so the
  documentation stays honest.
- **Errors**: shifted layouts, short axes, narrow stencils, `sparse_from`.
- **Helper**: the reduction against `star(de_rham(...))` built by hand,
  and the dual-hosted Poisson rates with it.
- **Python**: mirror tests in `python/tests`.

## G. Documentation and order of work

Docs: a subsection of "High-order Hodge stars" in `linear-operators.rst`
(definition, the two factors, what the dual cochains are, measured rates,
when to pick it over `Full` on a shifted layout); the theory page on Hodge
star constructions (the variant as the library's quadrature mass star);
`boundary-conditions.rst` for the natural data; `testing.rst`, README
status list, `TODO.md`.

Steps, each its own PR on Chris's go:

1. **Tables and checks (offline).** The generator script with both
   layouts and both orders; the selection rule for the free parameters at
   order 6, which has to keep the norm weights positive (H.3); 2D and 3D
   tensor-product checks including the Hodge Laplacian of 1-forms and
   mixed boundary data; the minimum axis lengths. No library change apart
   from the script.
2. **The variant.** Enum, tables, kernel branch, inverse, build-time
   checks, Python mirror, identity and contract tests, error tests.
3. **Boundary star, helper, accuracy tests, docs.** The boundary star of
   the variant and its natural data, the dual reduction helper, the
   accuracy tests of section F, the documentation, the `TODO.md` update.
   Delete this file.

## H. Decisions

Chris decided every question in review on 2026-12-08:

1. **Name: `Sbp`.** `HighOrderVariant::Sbp` in C++ (the casing of `Pam`
   and `Full`), `HighOrderVariant.SBP` in Python.
2. **Source of the tables: our own generator.** The conditions are linear
   and the order-4 blocks are unique.
3. **Free parameters at order 6: decided in step 1** from the 2D Poisson
   errors, as for the shifted closures. The rule must keep the norm
   weights positive, which the smallest-residual choice alone does not on
   `UniformDual`.
4. **Layouts: `UniformPrimal` and `UniformDual`.** The shifted layouts
   throw `TypeError`.
5. **Dual-hosted data: add the helper** (section D), and document it.
6. **Kernel: the fused tensor-product kernel** with the wider radius, for
   now. The factored form (two sweeps per axis) goes to `TODO.md` if the
   measurements of step 2 call for it.
7. **Inverse direction: Krylov**, as now.
8. **Boundary star: included**, in step 3.
9. **Operators that read dual cochains as integrals: documentation only.**
10. **Periodic grids: allowed.** The variant is the interior stencil alone
    there.

## I. What step 1 found

Step 1 added `tools/generate_sbp_star.py` and
`tools/studies/sbp-norm-star/tensor_checks.py`; the numbers are in the
last section of `tools/studies/sbp-norm-star/FINDINGS.md`.

- **Selection rule (H.3), decided by Chris on PR #74: minimise stiffness
  wherever possible.** Stiffness is the spectral radius of the 0-form
  Laplacian times h^2. The minimal blocks are stiff (order 4: 9.2 on
  `UniformPrimal`, 29.5 on `UniformDual`; order 6 by smallest residual:
  30 and 406). One size larger, the free parameters bring every table to
  the interior value (5.5 at order 4, 6.2 at order 6). Blocks: 4 x 5 at
  order 4, 5 x 7 (`UniformPrimal`) and 6 x 9 (`UniformDual`) at order 6.
  Rule: smallest stiffness with wall weights >= 0.05 and the smallest
  eigenvalue of the edge factor >= 0.1, then the smallest degree-(p + 1)
  residual within 1% of that stiffness. The order-4 tables are no longer
  unique, so no longer simple fractions; all tables are still exact
  solutions of the conditions.
- **Accuracy of that choice.** Errors drop by 2 to 5 times on three
  tables. On `UniformDual` at order 6 they grow by 5 to 6 times, same
  rates.
- **Tables.** Edge factor wall rows: 4 of radius 3 (order 4), 6 of
  radius 5 (`UniformPrimal` order 6), 8 of radius 7 (`UniformDual` order
  6); interior radius 2 and 4. Vertex factor: 5, 7 and 9 wall entries.
  Smallest bounded axis: 10, 14 and 18 cells. The build-time stencil
  width check needs the wall radius (3, 5, 7), not the interior one.
- **Kernel (H.6).** The fused tensor-product kernel loops over the wall
  radius on spanned axes, so a 3D cell star touches up to 15^3 source
  cells near `UniformDual` corners at order 6, 9^3 in the interior (Pam
  order 6: 5^3). Step 2 measures the cost; the factored form (one sweep
  per axis) goes to `TODO.md` if it is too slow.
- **Rates in 2D and 3D.** 0-form Poisson keeps 3 (order 4) and 4 (order 6)
  with Dirichlet, Neumann and mixed data. The Hodge Laplacian of 1-forms
  converges at third order at both orders, natural and essential data:
  it differentiates the wall layer of the 0-form error. The documentation
  in step 3 says so: order 6 brings no gain over order 4 for 1-forms.

## J. What step 2 found

Step 2 added the variant (enum, generated header
`src/stag/hodge_sbp_tables.hpp`, kernel branch, checks, Python mirror,
tests).

- **Preconditioner.** The diagonal-star Jacobi of the other variants did
  not converge for the 3D `UniformDual` order-6 inverse (533 s, no
  convergence): the wide wall rows are far from the diagonal star. The
  inverse is preconditioned instead with PETSc's default PC on the
  assembled Sbp stencil (ILU, block Jacobi with ILU in parallel): 0.09 s
  per solve on 28 x 18 x 18 after a setup of about 6 s.
- **Dual-sourced vertex stars.** When the primal partner cells are
  vertices, the inverse is the reciprocal of the diagonal vertex factor,
  applied directly (`is_sparse()` true), as section D says.
- **Stencil width on periodic axes** is the interior radius of the edge
  factor, `order - 2` (2 at order 4, 4 at order 6), not `order / 2`.
- **Cost (H.6).** On 24^3 bounded cells (local unoptimized build), per
  apply / assembly of the sparse stars:

  | star | Pam | Full | Sbp `UniformPrimal` | Sbp `UniformDual` |
  |---|---|---|---|---|
  | order 4, 2-forms | 0.006 s / 0.12 s | 0.014 s / 0.44 s | 0.012 s / 0.64 s | 0.012 s / 0.52 s |
  | order 4, 3-forms | 0.005 s / 0.11 s | 0.005 s / 0.11 s | 0.021 s / 1.0 s | 0.018 s / 1.1 s |
  | order 6, 2-forms | 0.015 s / 0.33 s | 0.071 s / 2.2 s | 0.046 s / 1.4 s | 0.044 s / 2.2 s |
  | order 6, 3-forms | 0.018 s / 0.46 s | 0.018 s / 0.47 s | 0.073 s / 4.3 s | 0.097 s / 9.4 s |

  Sbp's 0- and 1-form stars are cheaper than any (diagonal, and one axis
  of A). The 3-form star at order 6 has 579 (`UniformPrimal`) and 770
  (`UniformDual`) entries per row against Pam's 107. The factored kernel
  is recorded in `TODO.md`.
