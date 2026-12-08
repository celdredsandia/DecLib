# Staggered SBP norm weights as a high-order Hodge star: 1D and 2D study

Offline study (2026-12-08), not part of the build or tests. NumPy only, except that `stag_sbp.py` needs SciPy
for the order-6 block of the uniform dual layout. Run from this directory (`results.txt` holds the output):

- `python3 stag_sbp.py`: builds staggered summation-by-parts operators (interior order 4 or 6, wall order 2 or 3)
  from their linear conditions, writes them as stars, and solves the 1D Poisson problem.
- `python3 dual_dec.py`: the dual-hosted Poisson problem in DEC form, with two readings of the dual cochains.
- `python3 poisson2d_sbp.py`: the 2D tensor product.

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
