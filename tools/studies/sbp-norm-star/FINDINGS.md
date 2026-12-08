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

`tools/generate_sbp_star.py` replaces `stag_sbp.py` for the library: same conditions, NumPy only (the linear and
quadratic programs of the selection rule are solved by enumerating active sets), and the blocks are solved in
rational arithmetic once the free values are fixed, so every condition holds to round-off and the order-4 tables
are exact fractions. `tensor_checks.py` checks the tables in 2D and 3D. Outputs: `results-generator.txt`,
`results-tensor.txt`, `results-margins.txt`.

Order-6 selection rule. The smallest degree-4 residual alone (the rule of `stag_sbp.py`) gives `UniformDual`
wall rows of the edge factor with entries up to 91 and a 0-form Laplacian whose spectral radius is 66 times that
of the interior stencil (406 h^-2 against 6.2 h^-2); on `UniformPrimal` it is 5 times (30 h^-2). Explicit time
steps scale with the inverse of that radius, and the inverse star's Krylov solve with the spread of the edge
factor. Adding the size of the `Q` wall block to the objective fixes it:

    minimise |degree-4 residual|^2 + alpha |Q block|^2,  every wall norm weight >= margin * (largest smallest weight)

| layout | alpha | margin | smallest weight | eigenvalues of A | stiffness (h^2 rho) | 2D Dirichlet N=128 | 2D 1-form N=64 |
|---|---|---|---|---|---|---|---|
| UniformPrimal | 0 | any | 0.131 | 0.19 .. 8.4 | 30.2 | 3.4e-8 | 2.7e-5 |
| UniformPrimal | 30 | any | 0.131 | 0.33 .. 2.3 | 7.8 | 8.1e-8 | 6.1e-5 |
| UniformPrimal | 100 | any | 0.131 | 0.42 .. 2.0 | 6.4 | 9.5e-8 | 7.3e-5 |
| UniformDual | 0 | 0.5 | 0.165 | 0.10 .. 91 | 406 | 1.7e-7 | 1.2e-4 |
| UniformDual | 30 | 0.5 | 0.165 | 0.084 .. 9.5 | 34.0 | 1.4e-7 | 1.0e-4 |
| UniformDual | 100 | 0.5 | 0.165 | 0.032 .. 8.2 | 25.9 | 1.5e-7 | 1.7e-4 |
| UniformDual | 10^4 | 0.5 | 0.165 | 0.005 .. 8.1 | 25.2 | 2.8e-6 | 1.7e-3 |

Chosen: alpha = 30, margin = 0.5. On `UniformDual` it keeps the errors of the residual rule (slightly better)
with a 12 times smaller spectral radius, close to the 29.5 of the unique order-4 block on that layout; larger
alpha shrinks the smallest eigenvalue of the edge factor and the errors grow. On `UniformPrimal` it trades a
factor 2 in error for a factor 4 in stiffness. On `UniformPrimal` the margin never binds (the smallest weight,
Hc_0 = 0.131, is the same for every choice); on `UniformDual` it binds on Hn_2.

Tables. The edge factor's wall rows reach further than its interior stencil at order 6: radius 5 in the first
row against 4 in the interior (2 and 2 at order 4). Wall rows: 3 (order 4) and 6 (order 6) for the edge factor,
4 and 7 for the vertex factor. Smallest bounded axis for which the tables reproduce the operator: 8 cells
(order 4) and 14 (order 6), on both layouts.

Tensor-product checks (relative max error against the de Rham map, rates over the last two refinements):

| | UniformPrimal 4/2 | UniformPrimal 6/3 | UniformDual 4/2 | UniformDual 6/3 |
|---|---|---|---|---|
| 2D 0-form Poisson, Dirichlet / Neumann / mixed, N=128 | 1.4e-6, 3.0 | 8.1e-8, 4.1 | 4.6e-6, 3.0 | 1.4e-7, 4.2 |
| 3D 0-form Poisson, Dirichlet / Neumann / mixed, N=64 | 1.1e-5, 3.0 | 1.9e-6, 4.3 | 3.8e-5, 3.0 | 3.9e-6, 4.5 |
| 2D 1-form Hodge Laplacian, natural / essential, N=64 | 3.0e-5, 3.0 | 6.1e-5, 2.9 | 8.4e-5, 2.9 | 1.0e-4, 2.9 |
| 3D 1-form Hodge Laplacian, natural / essential, N=32 | 2.4e-4, 2.7-3.0 | 4.5e-4, 2.5-2.8 | 6.3e-4, 2.8 | 7.7e-4, 2.5-2.7 |

- 0-form Poisson keeps the 1D rates (3 and 4) in 2D and 3D, with Dirichlet, Neumann and mixed data. The
  Neumann data are the flux weighted by the vertex factors of the axes in the wall (the boundary star of the
  primal boundary reduction).
- The Hodge Laplacian of 1-forms converges at third order at both orders. In 1D it is the gradient of a
  Neumann 0-form problem: the 0-form error at order 6 is fourth order but concentrated at the walls, and its
  difference quotient is third order there (interior rows are fourth order or better). So order 6 does not
  improve 1-forms over order 4 in the max norm; the order-6 errors are even 1.5 to 2 times larger at these
  sizes.
