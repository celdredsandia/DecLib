# Staggered SBP norm weights as a high-order Hodge star: 1D, 2D and 3D study

Offline study (2026-12-08), not part of the build or tests. NumPy only, except that `stag_sbp.py` needs SciPy
for the order-6 block of the uniform dual layout. The library's tables come from `tools/generate_sbp_star.py`
(NumPy only; last section). Run from this directory (`results.txt` holds the output of the first three):

- `python3 stag_sbp.py`: builds staggered summation-by-parts operators (interior order 4 or 6, wall order 2 or 3)
  from their linear conditions, writes them as stars, and solves the 1D Poisson problem.
- `python3 dual_dec.py`: the dual-hosted Poisson problem in DEC form, with two readings of the dual cochains.
- `python3 poisson2d_sbp.py`: the 2D tensor product.
- `python3 tensor_checks.py [--margins]`: 2D and 3D checks of the generated tables, and the order-6 selection
  rule sweep.

## Construction

Wall units (h = 1), uniform primal layout: nodes x_j = j, points c_0 = 0 (wall), c_k = k - 1/2, c_{N+1} = N.
(The uniform dual layout, with wall cells 3/2 wide, is in its own section below.)
`Dc` maps node values to derivatives at the points, `Dn` point values to derivatives at the nodes, with diagonal
norms `Hc` (points) and `Hn` (nodes) and `Hc Dc + (Hn Dn)^T = B`, the exact boundary operator. With `Q = Hc Dc`
unknown in a wall block, the accuracy conditions of both operators up to degree p are linear in `(Q, Hc, Hn)`.

`Dc` annihilates constants, so `Dc = S d` with `d` the exact differences along the primal edges. The stars are

    star_0 = Hn (diagonal),    star_1 = A = S^T Hc S (banded, symmetric positive definite),
    K = d^T star_1 d = Dc^T Hc Dc,    -u'' ~ Hn^{-1} K u.

## Results

- 4/2: block of 3 points x 4 nodes, unique. Hn = (17/48, 59/48, 43/48, 49/48), Hc = (1/9, 7/8, 73/72)
  (wall first). Hn is the classical fourth-order diagonal SBP norm.
- 6/3: block of 5 points x 7 nodes, 4 free parameters, fixed here by the smallest degree-4 residual. All weights
  are positive.
- 1D Poisson, u = sin(pi x + 0.5), relative max error at N = 256, against the closures of
  `../sbp-wall-closures` on the same problem:

| | closures on the shifted layouts | SBP norm weights, uniform primal layout |
|---|---|---|
| order 4, Dirichlet | 1.1e-7 to 3.0e-7, rate 3 | 1.6e-7, rate 3.0 |
| order 4, Neumann | 2.9e-6, rate 2 | 1.5e-7, rate 3.0 |
| order 6, Dirichlet | 1.7e-7 to 3.0e-7, rate 3 | 2.1e-9, rate 4.0 |
| order 6, Neumann | 3.0e-6, rate 2 | 2.1e-9, rate 4.0 |

- 2D Poisson (tensor product, N = 64): rate 3.0 at order 4 and 4.1 at order 6, for Dirichlet and for Neumann
  data. The Neumann flux on a wall is weighted by the node norm along the wall.

## What the dual cochains are

The stars are not consistent as maps between cell integrals:

- `star_1` applied to exact edge integrals matches the point values at the dual vertices to second order in
  the interior, and to first order in the rows next to a wall.
- `star_0` at the wall vertex is 17/48 h u_0, against the half dual cell integral h u_0 / 2.

They are consistent in the quadrature sense, and the composite operators have the stated orders. The dual
cochains of this star are norm-weighted values `y = S^T Hc w` (w the point values, walls included), which is the
star of the primal reduction of the Hodge dual.

`dual_dec.py`, dual-hosted Poisson with wall values as data, max error at N = 256:

| data and comparison | order 4 | order 6 |
|---|---|---|
| de Rham data (point values), compared with point values | 1.6e-3, rate 1 | 2.6e-3, rate 1 |
| norm-weighted data, compared with norm-weighted values | 9.0e-8, rate 3 | 9.5e-10, rate 4 |
| norm-weighted data, compared with point values | 1.6e-3, rate 1 | 2.6e-3, rate 1 |

So dual-hosted data must use the norm-weighted reduction with this star, and its dual-hosted results are
norm-weighted values, not cell integrals.

## Uniform dual layout

Asked for in review (2026-12-08). Nodes x_0 = 0, x_j = j + 1/2; points c_k = k; the same linear conditions.

- 4/2: block of 3 points x 4 nodes, unique, positive. Hc = (3/8, 7/6, 23/24), Hn = (0.501587, 1.930556, 0.425,
  1.142857). Poisson rate 3.0 with Dirichlet and with Neumann data (5.3e-7 at N = 256).
- 6/3: block of 5 points x 7 nodes, 4 free parameters. The smallest-residual choice has a negative node weight
  here, so the free parameters must also keep the weights positive. A linear program shows the largest
  smallest weight is 0.330. With the blend used in `stag_sbp.py` (towards the smallest residual while every
  weight stays above a quarter of that optimum) the weights are positive (smallest 0.084) and Poisson
  converges at rate 4.1 with both kinds of data (8.0e-9 at N = 256).
- The selection rule for the free parameters therefore has to carry a positivity margin on both layouts.

## Tables, selection rule and tensor-product checks

`tools/generate_sbp_star.py` replaces `stag_sbp.py` for the library: same conditions, NumPy only, and the blocks
are solved in rational arithmetic once the free values are fixed, so every condition holds to round-off.
`tensor_checks.py` checks the tables in 2D and 3D. Outputs: `results-generator.txt`, `results-tensor.txt`.

### Stiffness decides the blocks (Chris, 2026-12-08: "minimize stiffness wherever possible")

Stiffness here is the spectral radius of the 0-form Laplacian `Hn^-1 d^T A d` times h^2; explicit time steps
scale with its inverse. The interior stencils give 5.44 (order 4) and 6.17 (order 6). The minimal blocks of the
earlier sections are stiffer: 9.2 and 29.5 for the unique order-4 blocks (`UniformPrimal`, `UniformDual`); at
order 6 the smallest-residual choice gives 30 and 406, and the smallest stiffness the 5 x 7 block allows is
6.15 on `UniformPrimal` but 19 on `UniformDual`.

Stage 1 of the rule (smallest stiffness with every wall weight >= 0.05 and the smallest eigenvalue of `A` >= 0.1)
on larger blocks:

| | 3x4 | 4x5 | 4x6 | 5x6 | 5x7 | 6x8 | 6x9 |
|---|---|---|---|---|---|---|---|
| UniformPrimal order 4 | 9.18 (unique) | 5.49 | 5.49 | 5.49 | 5.49 | 5.49 | |
| UniformDual order 4 | 29.5 (unique) | 5.49 | 5.49 | 5.49 | | | |
| UniformPrimal order 6 | | | | | 6.15 | 6.15 | 6.15 |
| UniformDual order 6 | | | | | 19.0 | 6.37 | 6.16 |

So the smallest blocks that reach the interior stiffness are 4 x 5 at order 4 and 5 x 7 / 6 x 9 at order 6.
Stage 2 then takes the smallest degree-(p + 1) residual within 1% of that stiffness.

Effect, against the earlier choice (minimal blocks; order 6 with the residual rule plus a block-size penalty):

| | stiffness before / now | 2D Dirichlet N=128 before / now | 2D 1-form N=64 before / now |
|---|---|---|---|
| UniformPrimal 4/2 | 9.2 / 5.5 | 1.4e-6 / 2.7e-7 | 3.0e-5 / 7.4e-6 |
| UniformDual 4/2 | 29.5 / 5.5 | 4.6e-6 / 2.4e-6 | 8.4e-5 / 2.9e-5 |
| UniformPrimal 6/3 | 7.8 / 6.2 | 8.1e-8 / 2.6e-8 | 6.1e-5 / 2.3e-5 |
| UniformDual 6/3 | 34 / 6.2 | 1.4e-7 / 7.9e-7 | 1.0e-4 / 6.0e-4 |

On three of the four tables the least stiff block is also more accurate. On `UniformDual` at order 6 it costs a
factor 5 to 6 in error (3D 1-form Hodge Laplacian at N=32: 4.2e-3 against 7.7e-4, and still pre-asymptotic
there, rate 2.4 natural / 1.9 essential); the eigenvalue floor of `A` binds there, and the optimiser found no
feasible block with a floor of 0.3.

Tables. The wall rows of the edge factor reach further than its interior stencil: radius 3 at order 4 (interior
2), 5 on `UniformPrimal` and 7 on `UniformDual` at order 6 (interior 4). Wall rows of the edge factor: 4 (order
4), 6 and 8 (order 6); of the vertex factor: 5, 7 and 9. Smallest bounded axis for which the tables reproduce
the operator: 10 cells (order 4), 14 (`UniformPrimal` order 6), 18 (`UniformDual` order 6).

### Tensor-product checks

Relative max error against the de Rham map, rates over the last two refinements; see `results-tensor.txt` for
every case. 0-form Poisson keeps the 1D rates (3 and 4) in 2D and 3D, with Dirichlet, Neumann and mixed data.
The Neumann data are the flux weighted by the vertex factors of the axes in the wall (the boundary star of the
primal boundary reduction).

The Hodge Laplacian of 1-forms converges at third order at both orders, with natural and essential data. In
1D it is the gradient of a Neumann 0-form problem: the 0-form error at order 6 is fourth order but concentrated
at the walls, and its difference quotient is third order there (interior rows are fourth order or better). So
order 6 does not improve 1-forms over order 4 in the max norm.

## In the library (correction and later findings)

The variant is `HighOrderVariant::Sbp`; the user guide ("Summation-by-parts high-order stars") describes it.
Decisions taken in review of the plan (2026-12-08): our own generator; order-6 free parameters chosen to
minimise stiffness with positive weights (section above); `UniformPrimal` and `UniformDual` only (shifted
layouts throw); a helper for dual-hosted data; the fused tensor-product kernel for now (the factored kernel is
in `TODO.md`); Krylov inverse, preconditioned with ILU of the assembled stencil (Jacobi on the diagonal star
did not converge for the 3D `UniformDual` order-6 inverse); the boundary star included; operators that read
dual cochains as integrals documented only; periodic axes allowed (stencil width `order - 2`).

**Dual-hosted data: point values, not the star of edge integrals.** The sections above equate the
norm-weighted reduction with "the star of the primal reduction of the Hodge dual", i.e. `A` applied to edge
integrals. They are not the same: along an axis the partner cell spans, the reduction that gives the variant's
orders is `S^T H_c` applied to point values at the cell centres and walls. With `A` applied to edge integrals
the 1D dual-hosted Poisson problem converges at 2.07 (order 4) and 3.02 (order 6); with the point reduction at
3.01 and 4.04 (1D check with the factors of `generate_sbp_star.py`, N = 32 to 256). The library's `star_reduction` and the natural
data of `Form::set_boundary_values(..., options)` use the point reduction; `tools/generate_sbp_star.py` now
also emits the wall rows of `S` and `H_c` for it. In 2D, dual-hosted 0-form Poisson measures 2.5-3.0 (order
4) and 4.0-4.4 (order 6), and about 1 with de Rham data.

**1-forms with nonzero wall data.** The third-order 1-form rate above holds for the study's field, whose
wall terms vanish. The 2D 1-form Hodge Laplacian with nonzero essential or natural data on every face
measures 1.9-2.4 at order 4 and 3.0-3.15 at order 6 (18 to 36 cells; the diagonal star 0.7-1.9). With de Rham
natural data instead of the norm-weighted reduction the error is O(1). The order-4 rate is open in `TODO.md`.
