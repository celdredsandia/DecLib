# Plan: a summation-by-parts variant of the high-order Hodge star (4/2 and 6/3 at walls)

This file is a plan, not documentation. It describes what to add, how it
builds on the code that exists now, how it is tested and documented, and
the questions that need a decision from Chris (section H, each with a
proposal). When the work is done this file is deleted and the matching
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
  `h (17/48, 59/48, 43/48, 49/48)` at order 4.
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
  next to a wall. The vertex factor at the wall vertex is `17/48 h u`
  against the half-cell integral `h u / 2`. The accuracy is in the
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
  dual-hosted results read through the inverse star (H.5).
- Operators that read dual-hosted cochains as cell integrals (extrusion
  and the Lie derivative on dual-hosted forms, `declib.post` proxies of
  dual-hosted fields) see a first-order mismatch at walls when the field
  came from this star. No guard is proposed, only documentation (H.9).

## D. Library changes

- **API.** `HighOrderVariant::Sbp` (H.1), chosen with
  `HodgeOptions::high_order(order, HighOrderVariant::Sbp)`, orders 4 and 6.
  Python mirror `HighOrderVariant.SBP`.
- **Sparse direction.** The primal-sourced star is the sparse one.
  `sparse_from` set to `Complex::Dual` throws `TypeError` for this variant.
  A dual-sourced star whose primal partner cells are vertices is the
  inverse of a diagonal matrix, so it is applied directly and reports
  `is_sparse()`.
- **Tables.** A generator script `tools/generate_sbp_star.py`, grown from
  `stag_sbp.py`, writes the wall rows of `Hn` and of `A` for orders 4 and 6
  into a generated header, as `generate_hodge_closures.py` does (H.2, H.3).
  Order 4 is unique and can be emitted as rationals.
- **Kernel.** `src/stag/hodge_high_order.cpp` already applies a tensor
  product of per-axis tables indexed by global position, with a radius per
  axis. The variant adds a branch that fills the tables with the full
  factors (`A` with radius 2 or 4 on spanned axes, `Hn` with radius 0 on
  the others) and skips the measure scalings, since the factors carry the
  lengths. Apply, transpose (the factors are symmetric) and assembly reuse
  the existing code (H.6).
- **Inverse.** The inverse direction is `sign * inverse`, a Krylov solve
  preconditioned by the diagonal star, as now (H.7).
- **Checks at build time** (`check_high_order`): every bounded axis is
  `UniformPrimal` (H.4); the topology stencil width is at least 2 at order
  4 and 4 at order 6; every bounded axis has enough cells for two wall
  blocks and an interior row (the generator reports the minimum). Each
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
  1-forms, whose rates step 1 measures first; the
  consistency of the star against the norm-weighted reduction; and the
  documented low rates against the de Rham map of the dual grid, so the
  documentation stays honest.
- **Errors**: other layouts, short axes, narrow stencils, `sparse_from`.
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
   orders; the selection rule for the free parameters at order 6 (H.3); a
   comparison with the published operators (H.2); 2D and 3D tensor-product
   checks including the Hodge Laplacian of 1-forms and mixed boundary
   data; the minimum axis lengths. No library change apart from the
   script.
2. **The variant.** Enum, tables, kernel branch, inverse, build-time
   checks, Python mirror, identity and contract tests, error tests.
3. **Boundary star, accuracy tests, docs.** The boundary star of the
   variant and its natural data, the accuracy tests of section F, the
   documentation, the `TODO.md` update. Delete this file.

## H. Decisions

Questions for Chris, each with a proposal:

1. **Name.** `HighOrderVariant::Sbp`. Alternative: `NormWeighted`.
   Proposal: `Sbp`.
2. **Source of the tables.** Our own generator (the conditions are linear
   and the order-4 block is unique), or the published coefficients of
   O'Reilly, Lundquist, Dunham and Nordström (2017). Proposal: our
   generator, compared with the published operators in step 1.
3. **Free parameters at order 6.** Four remain. Candidates: smallest
   degree-4 residual (the study's rule), smallest 2D Poisson error,
   smallest spectral radius of the Laplacian (time step). Proposal: decide
   in step 1 from the 2D Poisson errors, as for the shifted closures.
4. **Layouts.** `UniformPrimal` only, `TypeError` on `UniformDual` and the
   shifted layouts. The same linear conditions can be solved for
   `UniformDual` later. Proposal: `UniformPrimal` only.
5. **Dual-hosted data.** Document that dual-hosted data are
   `star(de_rham(Hodge dual))`, or add a helper that does it. Proposal:
   document it, and add the helper only if a downstream code needs it.
6. **Kernel.** Reuse the fused tensor-product kernel with the wider radius
   (needs stencil width 4 at order 6, and rows of up to 9^3 entries for
   3-forms in 3D), or apply each axis as two sweeps (`S`, then `S^T`) with
   the narrow radius. Proposal: fused first, measure in step 2, and note
   the factored form in `TODO.md` if it matters.
7. **Inverse direction.** Krylov as now, or direct banded solves per axis
   (the factors are a tensor product). Proposal: Krylov now.
8. **Boundary star.** Include the high-order boundary star of this variant
   in step 3, or defer it and document Neumann problems in 2D and 3D as
   reduced at corners. Proposal: include it.
9. **Operators that read dual cochains as integrals.** Documentation only,
   or a `TypeError` when extrusion or the Lie derivative is built on a
   dual-hosted space together with this variant. Proposal: documentation
   only, since the operators do not know where a form came from.
10. **Periodic grids.** Allow the variant on fully periodic grids, where it
    is the interior stencil alone. Proposal: yes.
