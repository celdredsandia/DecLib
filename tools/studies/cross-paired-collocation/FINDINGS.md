# Fourth-order Hodge stars on curvilinear grids: study (2026-12-09)

Question from Chris: can the metric-averaged or the Codecasa (discrete geometric) star be taken from
second to fourth order, and does the electrodynamics (FDTD, Yee-like) or diffusion literature have
other fourth-order stars for curvilinear grids?

Offline study, not part of the build or tests. It builds on `docs/theory/hodge-star-constructions.md`
and on `../sbp-norm-star/FINDINGS.md` and does not repeat them. Scripts and their output are in this
folder (NumPy only; run each with `python3 <script>`). The plan that follows from it is
`plans/TODO-cross-paired-collocation-star.md`.

## Short answers

1. **Not as they stand.** Both stars are symmetric in the cell-by-cell pairing and hold cell integrals
   on both grids. That combination is exactly the one the limit of second order forbids on any grid
   with stretching, so no choice of weights, stencil width or dual vertices lifts either of them to
   order 4. Measured: the symmetric part of a fourth-order star is second order again (section 1).
2. **The metric-averaged star does have a fourth-order form if the symmetry is asked for in a sparse,
   metric-free pairing instead of the cell-by-cell one** (section 2). It keeps cell integrals on both
   grids to order 4, is exactly symmetric positive definite in that pairing, keeps the exact `d`, and
   its mass matrix is the staggered summation-by-parts (SBP) star. In 2D on a skewed, distorted
   periodic map it gives order 4 for the star itself, for Poisson and for Maxwell eigenvalues. It is
   the collocation counterpart of the MGD `CrossPaired` star, and the same family as the SBP-DEC star
   ruled out on 2026-12-08. What is new is that its dual side can be read as true cell integrals.
3. **The Codecasa star has no cell-local fourth-order form with one degree of freedom per cell.** Its
   authors' own high-order versions add degrees of freedom. With the DEC degrees of freedom kept, the
   "energetic" construction with a wider basis is the MGD mass star already planned (section 3).
4. **Literature:** nothing found escapes the three-way choice (sparse, symmetric in the cell pairing,
   cell integrals on both grids). Every fourth-order curvilinear scheme found gives up one of them or
   adds degrees of freedom (section 4). The closest relatives of the two constructions that satisfy
   Chris's requirements are Kapidani and Vázquez (splines, 2022 and 2023) for the cross-paired star
   and O'Reilly and Petersson (2020) / Shashkin et al. (2025) for the SBP mass matrix.

## 1. Why neither star extends directly

For a star `S` that is symmetric in the cell pairing, with residual `r(u) = S R u - R~ *u`,

    R v . r(u) - R u . r(v) = B(u,v) - B(v,u),   B(v,u) = sum_i int_{sigma_i} v  int_{sigma~_i} *u,

and on a map `x = Phi(s)` the right side is `+-(h^2/24) int Phi'' (v u_s - u v_s) ds`. So a star that is
symmetric in the cell pairing is at most second order as a map between cell integrals, whatever its
stencil. The metric-averaged and discrete geometric stars are both of this kind, which is why they
are second order and stay there.

Three refinements of that statement, checked in `star1d.py` and `star2d.py`:

- **In terms of polynomial exactness.** The discrete geometric star is exact for uniform fields. A
  symmetric star can be made exact for linear fields too (in 1D the matrix `[1,6,1]/8` scaled by the
  local spacings, which is the integral of the piecewise-linear interpolant over the dual cells). It
  cannot in general be exact for quadratics on a stretched grid: that would make it third-order
  consistent, which the limit forbids. Fourth order needs cubics.
- **The obstacle is stretching, not skewness.** `B` is exactly symmetric on any uniform affine grid
  (parallelograms, parallelepipeds), because every primal cell and its dual share a centre of
  symmetry. There the fourth-order star with cross terms (`Full` plus a constant off-diagonal metric
  through the interpolation stencil `[-1,9,9,-1]/16`) is sparse, exactly symmetric in the cell pairing
  and maps cell integrals to cell integrals at order 4. Measured on a sheared grid (`sigma = 0.5`):
  errors 9.9e-4, 6.6e-5, 4.2e-6 at N = 16, 32, 64 (rate 3.98), cell-pairing asymmetry at round-off.
- **Symmetrizing a fourth-order star gives second order.** Take the sparse fourth-order reduction
  star in reference space and keep `(S + S^T)/2`. In 1D (`a = 0.5`, N = 16 to 256) the star and the
  Poisson solution both converge at rate 2.00, with errors 5 to 8 times smaller than the diagonal
  star. The non-symmetric original converges at rate 4.00. Its asymmetry in the cell pairing is
  O(h^2) in the bilinear form (3.9e-5 at N = 256) and O(h) in the matrix norm.

## 2. A fourth-order metric-averaged star: the cross-paired collocation star

### Construction

Work in reference space, where the pulled-back components are smooth and the cells are uniform. For
a primal `k`-cell spanning the axes `A` (its dual cell spans the complement `A^c`):

    S = A_{A^c}  T  D_A            (primal k-cochains -> dual (n-k)-cochains)
    M = D_A^T  T  D_A              (mass matrix, the inner product)
    P = D_A (x) D_{A^c}            (pairing of a primal k-cochain with a dual (n-k)-cochain)
    M = P^T S .

- `D = [-1, 26, -1]/24` is the cell-integral-to-point deconvolution along one axis (the stencil of the
  `Pam` and `Full` stars), applied along every axis of the source cell.
- `T` is a symmetric point stencil for `kappa_AB = sqrt(g) det(g^{-1})_AB`: the metric-averaged star
  with its two-point averages replaced by the four-point interpolation `[-1, 9, 9, -1]/16`. Two
  versions were tried:
  - `ma`: `kappa_AA` at the cell's own point, and for the cross terms the mean of "multiply by
    `kappa_AB`, then interpolate" and "interpolate, then multiply". Smallest stencil (2D: 17 entries
    per row of `T`, 41 per row of `M`).
  - `col`: `T = (1/m) sum_A E_A^T kappa(x_A) E_A`, where `E_A` brings every component to the points
    of component `A` (its own component untouched) and `m` is the number of components. Each term is
    positive semidefinite because `kappa` is positive definite at every point, and the terms have no
    common null vector, so `T` is positive definite **on every valid map, with no check**. Wider
    (2D: 65 entries per row of `T`, 113 per row of `M`).
- `A = D^{-1}` along the axes of the target dual cell: the exact inverse of the deconvolution, which
  turns point values back into cell integrals. `D` is a constant-coefficient circulant with symbol in
  `[1, 7/6]`, so its inverse is a Neumann series that gains a factor 13 per term (round-off after 13
  terms, measured), or a tridiagonal solve per grid line. Replacing `A` by the sparse average
  `[1, 22, 1]/24` gives an explicitly sparse star that is still order 4 and is symmetric in `P` up to
  a relative 5.8e-8 at N = 128 (it falls at rate 4).

At order 2 (`D = A = 1`, two-point averages) this is the metric-averaged star. On a uniform
rectilinear grid `T` is a constant and `S = A kappa D` is the `Full` star up to O(h^4) (`Full` uses the
sparse average). The mass matrix `M` is the staggered SBP star of the earlier survey, `G^T H G`.

### What it preserves

| property | status |
|---|---|
| exact `d`, exact Stokes | yes; `P` is metric-free and commutes with `d` (checked: `P0 d^T = d^T P1` to round-off) |
| symmetry | exact in the pairing `P` (`P^T S = M`, measured 1e-16); in the cell pairing only to O(h^2), as the limit requires |
| positivity | `M` positive definite; unconditional for `col`, measured for `ma` (below) |
| sparsity | `M`, `P`, `T` sparse; `S` is sparse stencils composed with `D^{-1}` along `n-k` axes (none for `n`-forms); `M_0` is diagonal, so the codifferential of 1-forms needs no solve |
| DEC degrees of freedom | cell integrals on both grids, order 4 in the interior |
| inner product, adjoint | `M_k`; `M_{k-1}^{-1} d^T M_k` equals the DEC codifferential `S_{k-1}^{-1} d~ S_k` exactly |

The earlier survey reported that the SBP star "matches the true dual cochain only to order 2". That
was `M b` read as a dual cochain. The dual cochain is `P^{-T} M b = S b`, and that is order 4. So the
SBP-DEC star and this one are the same operator on primal cochains; the pairing `P` is what was
missing to give its dual side a cell-integral meaning, exactly as `CrossPaired` does for the MGD
mass star.

### Measured (2D, `star2d.py`; map with shear 0.5 and distortion 0.25, grid lines down to 41 degrees, det J from 0.55 to 1.55)

| N | 16 | 32 | 64 | 128 | rate |
|---|---|---|---|---|---|
| star vs true dual cochains, order 2 | 3.1e-2 | 8.4e-3 | 2.1e-3 | 5.3e-4 | 2.00 |
| star vs true dual cochains, `ma` | 3.8e-3 | 2.7e-4 | 1.7e-5 | 1.1e-6 | 3.99 |
| star vs true dual cochains, `col` | 8.6e-3 | 6.2e-4 | 4.0e-5 | 2.5e-6 | 3.99 |
| asymmetry in the cell pairing (`ma`, `col`) | 1.6e-2 | 4.1e-3 | 1.0e-3 | 2.6e-4 | 2.00 |
| asymmetry in the pairing `P` | 1e-16 | 1e-16 | 1e-16 | 1e-16 | exact |
| Poisson, 0-forms, order 2 | 6.6e-2 | 2.0e-2 | 5.2e-3 | 1.3e-3 | 1.97 |
| Poisson, 0-forms, `ma` | 1.1e-2 | 8.2e-4 | 5.4e-5 | 3.4e-6 | 3.99 |
| Poisson, 0-forms, `col` | 1.0e-2 | 7.2e-4 | 4.5e-5 | 2.9e-6 | 3.98 |

Maxwell eigenvalues (`curl^T M2 curl e = lambda M1 e`, first 8 nonzero, N = 8 to 32): order 2 gives
1.2e-2 at N = 32 (rate 1.99); `ma` 2.2e-4 (rate 3.94); `col` 9.3e-5 (rate 3.97).

Positivity of `T` at N = 24 (smallest eigenvalue; the smallest eigenvalue of `kappa` over the grid is
the natural scale). All 14 maps tried were positive for all versions, including grid lines 3.6 degrees
apart. `ma` came closest to zero on a rough map (distortion at 4 cells per wavelength, grid lines 4.5
degrees apart): 0.0045 against 0.022 for `kappa`, where `col` had 0.054. So `ma` is conditional, with a
wide margin, and `col` is not.

### Walls (1D, `walls1d.py`)

With the 4/2 staggered SBP block of the earlier study (`Hc = (1/9, 7/8, 73/72) h`,
`Hn = (17/48, 59/48, 43/48, 49/48) h`) on the map `x = (e^{1.2 s} - 1)/(e^{1.2} - 1)`: write
`Dc = S d` and `Dn = S~ d~`. Then `S1 = K1 S` and `S0 = S~^{-1} K0` are the cross-paired stars, with
pairings `S^T Hc` and `Hn S~`. Both give true cell integrals at order 2 in the rows next to a wall
and order 4 inside (the 4/2 pattern), `S~` is invertible with condition number 2.8, the Laplacian is
symmetric to round-off, and Poisson converges at rate 3.0 with Dirichlet and with Neumann data
(1.3e-7 at N = 512). The SBP weights that looked like wrong dual-cell measures are pairing weights.

### Not tested

At the time of the first study: 3D, forms of degree 2 in 3D, walls in 2D with cross terms, order 6,
materials. Section 6 covers these. Still open: MPI.

## 3. The Codecasa (discrete geometric) star

Its defining properties are a cell-local symmetric positive definite matrix from piecewise-uniform
basis functions, and exactness for uniform fields. Three ways to raise the order, and where each
lands:

- **Same degrees of freedom, cell-local.** Not possible: a cell has too few degrees of freedom to
  fix a cubic field, and by section 1 a symmetric star cannot even be exact for quadratics on a
  stretched grid.
- **Same degrees of freedom, wider basis (the energetic approach with a higher-degree
  reconstruction).** This is a mass star of a compactly supported basis whose degrees of freedom are
  the cochains, which on a structured grid is the MGD mass star. It is symmetric positive definite
  with no check and sparse; its dual side holds basis-weighted integrals, and `CrossPaired` turns
  them into cell integrals. Nothing in the Codecasa literature improves on that.
- **More degrees of freedom per cell.** This is what the authors did: Kapidani, Codecasa and
  Schöberl (2D, 2021) and Codecasa, Kapidani, Schöberl and Wess (3D, 2026) keep the barycentric
  dual and the energy identity, with broken polynomial spaces on the pieces of the dual cells and
  block-diagonal mass matrices. Arbitrary order, explicit time stepping, simplicial meshes. The
  unknowns are no longer one integral per edge or face.

## 4. Literature map

"Class" refers to the table of the theory page: R = reduction (sparse, cell integrals, not
symmetric), M = mass (sparse, symmetric, dual side weighted), X = projection or cross-paired
(symmetric in a cross pairing, cell integrals or their analogue on both sides, a solve), + = more
degrees of freedom.

| Source | Setting | Class | Symmetric | Sparse | Curvilinear at order 4 |
|---|---|---|---|---|---|
| Schuhmann and Weiland 1998; Gedney and Roden 2000 | nonorthogonal FDTD / FIT | order 2 | yes, and they show the symmetric metric evaluation is what removes the late-time instability | yes | no (this is the metric-averaged star) |
| Xie, Chan and Zhang 2002 | explicit 4th-order staggered FDTD | diagonal metric (scale factors) | not checked | yes | orthogonal curvilinear only, point values |
| Kantartzis et al. 2002 and related | higher-order nonorthogonal FDTD | not accessible (abstract only) | not addressed in the abstract | yes | yes |
| Kormann and Sonnendrücker 2025 | dual-grid mimetic FD for PIC, orders 2 to 12 | R (`R~ * I`, interpolation and histopolation) | on equidistant Cartesian grids only; their energy result assumes it | yes | no, left as future work |
| Kapidani and Vázquez 2022 | spline complexes, primal degree p and dual p-1 | X (`K~^{-1} M`), a second global one, and a local quasi-interpolant one (R) | X yes after multiplying by the pairing; the local one is not, and loses accuracy for it | X no, local yes | yes (isogeometric maps) |
| Kapidani and Vázquez 2023 | explicit Maxwell with the above | X | energy conserved exactly | solves only with the metric-free pairing, as Kronecker products of 1D factors | yes |
| O'Reilly and Petersson 2020; Shashkin et al. 2025 | staggered SBP, covariant form | M by quadrature | yes | yes | yes; positivity limited by skewness in Shashkin et al. |
| Castillo, Hyman, Shashkov and Steinberg 1996 | support operators plus mapping, nonuniform grids | M by quadrature, diagonal weights | yes | yes | order 4 on smooth grids, point values, positive weights must be checked |
| Verstappen and Veldman 2003; Sanderse and Koren 2010 | symmetry-preserving 4th order by combining control volumes of size 1 and 3 | M by quadrature | yes | yes | in Sanderse and Koren's tests, fourth-order behaviour on smooth stretched grids at coarse resolution only, second order on fine or non-smooth grids |
| Castillo and Grone 2003; Corbino and Castillo 2020; Boada et al. 2024; Dumett 2025 | mimetic differences, curvilinear by Jacobian scaling | R | no (extended Gauss theorem) | yes | yes |
| Colella et al. 2011 | mapped-grid finite volumes, cell and face averages | R | no | yes | yes (the product rule with transverse-gradient corrections) |
| Kettunen et al. 2021; Lohi 2022 | higher-order Whitney forms on small simplices | + ; the Hodge relation is imposed at points | not addressed; Lohi leaves high-order Hodge operators to future work | yes | no |
| Kapidani, Codecasa and Schöberl 2021; Codecasa et al. 2026 | high-order cell method | + | yes | block diagonal | simplices, straight |
| Lipnikov, Manzini and Shashkov 2014 (review); Ambartsumyan et al. 2019 | arbitrary-order mimetic FD; higher-order multipoint flux mixed FE | + | yes | cell- or vertex-local | yes, with moments or extra flux degrees of freedom |
| Palha et al. 2014; Barham et al. 2021 | mimetic spectral elements | X inside an element | yes | element-local | yes, on a spectral-element grid |
| Rufat et al. 2014 | chain collocation | exact commuting | yes | no (global bases) | by mapping, spectral |
| Thuburn and Cotter 2015 | primal-dual finite elements | X | yes | no | lowest order |

Two things stand out. First, the electromagnetics literature reached the same fork: the high-order
reduction stars are symmetric only on uniform grids (Kormann and Sonnendrücker restrict to those and
their conservation proof needs it), and the stable curvilinear option is the cross-paired one with a
metric-free tensor-product pairing (Kapidani and Vázquez), which is the design of the MGD
`CrossPaired` star. Second, the diffusion literature either adds degrees of freedom or lands on the
quadrature mass star with diagonal weights.

## 5. Ranking for DecLib++ (symmetry, exact Gauss theorem and DEC degrees of freedom required)

1. **MGD stars as planned** (`Mass` and `CrossPaired`). Order 4 up to the walls, exact integration,
   positive definite with no check. The Kapidani and Vázquez papers are independent support for the
   cross-paired design and for the Kronecker solve of the pairing.
2. **Cross-paired collocation star** (section 2), as a lighter alternative or complement: the same
   three properties as `CrossPaired`, with a pairing that inverts in 13 stencil sweeps, a diagonal
   `M_0`, much smaller stencils, and the `Pam`/`Full`/`Sbp` stars as its rectilinear limit. Against
   it: walls are 4/2 (order 2 in the wall rows, Poisson rate 3) where MGD keeps 4; it is quadrature,
   not exact integration; it is the family ruled out on 2026-12-08. A small first use would be a
   cross pairing for the planned `Sbp` variant, which would give that variant true dual cochains.
3. **Fourth-order star with cross terms on uniform affine grids.** The only case where everything
   holds at once (sparse, symmetric in the cell pairing, cell integrals). Cheap, narrow in scope.
4. **Out under the stated requirements:** reduction stars (not symmetric), symmetrized reduction
   stars (second order), and everything that adds degrees of freedom.

## 6. Three dimensions, order 6, walls and tables (step 1 of the plan, 2026-12-09)

Scripts `axis.py`, `colloc.py` (shared code for 1 to 3 dimensions, every degree, periodic and bounded
axes), `periodic.py`, `walls.py`, `polynomial.py`; output in `results-periodic.txt`,
`results-walls.txt`, `results-polynomial.txt`. The per-axis tables come from
`tools/generate_sbp_star.py`, so the study runs on the library's stiffness-optimized `Sbp` tables.
Errors are relative max errors against exact cell integrals (Gauss quadrature on every primal and
dual cell). `'ma'` is the `Averaged` stencil, `'col'` the `Collocated` one, `'split'` is new (6.5).

### 6.1 Periodic maps: every degree, both orders, 3D

2D map as in section 2 (shear 0.5, distortion 0.25). 3D map with shear 0.4 on all three axis pairs
and distortion 0.2: `det J` down to 0.48, grid lines down to 49 degrees apart.

| star against true dual cochains | N = 16 | 32 | 64 | 128 | rate |
|---|---|---|---|---|---|
| 2D, 1-forms, order 4 `'ma'` | 7.5e-3 | 5.4e-4 | 3.6e-5 | 2.3e-6 | 3.98 |
| 2D, 1-forms, order 6 `'ma'` | 1.7e-3 | 4.0e-5 | 6.8e-7 | 1.1e-8 | 5.97 |
| 2D, 1-forms, order 6 `'col'` | 1.5e-3 | 3.3e-5 | 5.6e-7 | 8.9e-9 | 5.97 |
| 2D, 2-forms, order 4 / 6 | 8.5e-4 / 1.1e-4 | 5.6e-5 / 2.0e-6 | 3.5e-6 / 3.2e-8 | 2.2e-7 / 5.1e-10 | 3.99 / 5.98 |

| 3D, `'ma'` | N = 8 | 16 | 32 | 48 | last rate |
|---|---|---|---|---|---|
| 0-forms, order 4 / 6 | 1.2e-2 / 4.4e-3 | 9.1e-4 / 1.2e-4 | 6.4e-5 / 2.4e-6 | | 3.84 / 5.65 |
| 1-forms, order 4 | 4.9e-2 | 6.6e-3 | 5.0e-4 | 1.0e-4 | 3.90 |
| 1-forms, order 6 | 3.7e-2 | 2.2e-3 | 5.3e-5 | 5.0e-6 | 5.79 |
| 2-forms, order 4 | 4.9e-2 | 6.8e-3 | 5.2e-4 | 1.1e-4 | 3.88 |
| 2-forms, order 6 | 3.6e-2 | 2.1e-3 | 5.0e-5 | 4.8e-6 | 5.77 |
| 3-forms, order 4 / 6 | 9.3e-3 / 3.5e-3 | 9.0e-4 / 1.2e-4 | 6.2e-5 / 2.3e-6 | | 3.87 / 5.74 |

The star is symmetric in `P` to round-off in every row (1e-15 to 2e-14) and is not symmetric in the
cell-by-cell pairing (3e-5 to 1e-2), as the limit of second order requires. In 3D the grids are
still short of the asymptotic range at N = 32 (the map has a wavelength of one domain length and 49
degree cells); the rates keep rising towards 4 and 6.

Problems (`d^T M1 d u + M0 u = M0 f` for 0-forms; `d^T M2 d c + M1 c = M1 R(F)` for 1-forms in 3D):

| | coarse | | fine | rate |
|---|---|---|---|---|
| 2D 0-forms, order 4 `'ma'` / `'col'` (N = 32, 64, 128) | 6.1e-5 / 2.2e-4 | 3.9e-6 / 1.4e-5 | 2.4e-7 / 8.9e-7 | 3.99 |
| 2D 0-forms, order 6 `'ma'` / `'col'` | 2.0e-6 / 8.4e-6 | 3.2e-8 / 1.4e-7 | 5.1e-10 / 2.2e-9 | 5.99 |
| 3D 0-forms, order 4 `'ma'` / `'col'` (N = 8, 16, 32) | 1.0e-2 / 4.2e-2 | 7.9e-4 / 3.0e-3 | 5.1e-5 / 1.9e-4 | 3.94 / 3.97 |
| 3D 0-forms, order 6 `'ma'` / `'col'` | 2.9e-3 / 1.6e-2 | 7.9e-5 / 3.9e-4 | 1.4e-6 / 6.9e-6 | 5.79 / 5.81 |
| 3D curl curl + mass, order 2 | 2.2 | 0.62 | 0.17 | 1.83 |
| 3D curl curl + mass, order 4 `'ma'` / `'col'` | 0.68 / 0.37 | 6.1e-2 / 3.2e-2 | 4.3e-3 / 2.3e-3 | 3.82 / 3.85 |
| 3D curl curl + mass, order 6 `'ma'` / `'col'` | 0.31 / 0.20 | 1.1e-2 / 6.0e-3 | 2.0e-4 / 1.2e-4 | 5.72 / 5.66 |

Materials (0-forms, `-div K grad u + u = f`): a smooth scalar `w(x)` and a constant full tensor keep
the order, 4.00 and 5.98 in 2D, 3.86 to 3.96 and 5.67 to 5.74 in 3D at N = 32.

### 6.2 Positivity of the point stencil in 3D

Smallest eigenvalue of `T` at N = 8 (13 maps, 1-forms and 2-forms, `results-periodic.txt` section 5):

- `'col'` and `'split'` are positive definite on every map, as their construction says.
- `'ma'` is positive on moderate maps (49 degrees: 0.45 against 0.40 for the smallest eigenvalue of
  `kappa`) and **goes indefinite in 3D on strongly skewed coarse grids**: at grid lines 17 degrees
  apart order 6 has -0.013 where `kappa` has 0.027; at 11 degrees both orders are negative; with a
  distortion at 4 or 2 cells per wavelength it is negative from 18 degrees on. The 2D study had found
  it positive down to 3.6 degrees. The check of `Averaged` is therefore needed, and in 3D it will
  refuse grids that the second-order metric-averaged star accepts.
- The price of `'col'`: on a Cartesian grid its smallest eigenvalue is `1/m` (1/2 for 1-forms in 2D,
  1/3 for 1- and 2-forms in 3D) where `'ma'` has 1, because the interpolated terms vanish on the
  highest grid mode.

### 6.3 Stiffness and conditioning

Spectral radius times `h^2` of the 0-form Laplacian `M0^{-1} d^T M1 d` and of curl curl
`M1^{-1} d^T M2 d`, and the condition number of `M1` (order 4; order 6 in `results-periodic.txt`):

| | `'ma'` | `'col'` | `'split'` | order 2 |
|---|---|---|---|---|
| 2D Cartesian: Laplacian / curl curl / cond | 10.9 / 10.9 / 1.36 | 5.4 / 21.8 / 2.12 | 8.2 / 14.5 / 1.48 | 8 / 8 / 1 |
| 3D Cartesian | 16.3 / 16.3 / 1.36 | 5.4 / 16.3 / 3.11 | 9.1 / 16.3 / 1.91 | 12 / 12 / 1 |
| 2D map | 21.5 / 14.3 / 7.0 | 12.4 / 29.7 / 7.2 | 15.0 / 21.9 / 7.0 | 15.7 / 10.5 / 5.7 |
| 3D map | 27.2 / 22.8 / 6.0 | 13.5 / 25.4 / 8.6 | 15.5 / 22.2 / 6.8 | 19.7 / 16.4 / 4.8 |

`'col'` damps the highest modes of `M1` and of `M2`: the 0-form Laplacian is less stiff (a larger
explicit step for the wave equation), curl curl in 2D is twice as stiff (`M1` in the denominator),
and the highest grid modes are weighted wrongly, which shows in its 3 to 5 times larger errors for
0-form problems. Order 6 is about 13 percent stiffer than order 4.

### 6.4 Pairing solves

- **Periodic:** the symbol of `D` lies in `[1, 7/6]` (order 4) and `[1, 1.2417]` (order 6). The
  Chebyshev polynomial `q` with the smallest `max |1 - x q(x)|` on that interval reaches round-off at
  degree 10 (2e-15) and 12 (7e-16); degree 8 gives 4e-13 and 8e-12.
- **Bounded:** `S~` is square, banded and not symmetric next to the walls. Wall rows 5 x 6
  (`UniformPrimal` 4/2 and `UniformDual` 4/2, bands 4), 7 x 9 (`UniformPrimal` 6/3, bands 6), 9 x 11
  (`UniformDual` 6/3, bands 8). Condition numbers 2.65, 3.01, 2.80, 4.18, independent of N. Its
  spectrum is real and positive on three tables and has a small imaginary part (0.13) on
  `UniformDual` 6/3. A Chebyshev iteration on the interval of the real parts converges on all four
  to 1e-14 in 22 to 30 iterations, independent of N (24 to 384 cells). So a fixed polynomial of about
  30 terms serves bounded axes as well; a banded LU along pencils needs one sweep.

### 6.5 Interpolation at walls and a third metric stencil

**Wall rows of the interpolation.** The cross terms interpolate between the vertices and the points
(centres and wall points) of an axis. `T` is symmetric in the norm `H` only if the two directions
are adjoint in the norms, `Hc Ixc = (Hn Icx)^T`, the condition O'Reilly and Petersson use for
their staggered interpolation (so the plan's remark that any one-sided `I` keeps the symmetry was
wrong on bounded axes). The norms agree as quadratures only to degree `2p - 1`, so both directions
can be exact at walls to degree `p - 1` only (1 at order 4, 2 at order 6; interior 3 and 5): error
order `p`, the same as the wall rows of `S` and `S~`.

The conditions leave free parameters, and the choice matters. Taking the block with the smallest
next-degree residual gave wall rows with large entries, and `'ma'` lost positivity at the walls even
on a 66 degree map. What works: require the block to have norm 1 from the vertex norm to the point
norm, `|Hc^{1/2} Ixc Hn^{-1/2}|_2 = 1`, which is the least possible value (constants are
reproduced) and the value of the interior stencil. The generator takes the solution of the accuracy
conditions of least weighted norm, `min sum E_kj^2/(Hc_k Hn_j)` with `E = Hc Ixc`, on the SBP block
grown by one row and column until the norm is 1 (no growth on three tables, 8 x 11 on `UniformDual`
6/3). With these rows `'ma'` stays above the smallest eigenvalue of `kappa` at walls on all four
tables down to grid lines 12 degrees apart (2D, `results-walls.txt` section D).

**`'split'` stencil (not in the plan).** Write `kappa = diag(s)/m + kappa_r` with
`s_A = 1/(kappa^{-1})_AA`; `kappa_r` is positive semidefinite at every point. Put the first part at
each component's own points and collocate only `kappa_r`. It is positive definite by construction
like `'col'`, with less damping (smallest eigenvalue 5/9 against 1/3 in 3D Cartesian), stiffness and
conditioning between the two (6.3), the smallest 2D star error of the three (1.2e-6 against 2.3e-6
and 1.9e-6 at N = 128, order 4) and the smallest curl curl error in 3D (1.25e-3 against 4.3e-3 and
2.3e-3). It is not better everywhere: the 3D star of 1-forms at N = 32 has 1.1e-3 against 5.0e-4
for `'ma'` and 1.4e-3 for `'col'`, and the 0-form problems sit between the two (1.5e-4 against
5.1e-5 and 1.9e-4). Its stencil is that of `'col'`. A candidate for the `Collocated` step of the
plan.

### 6.6 Walls

The four tables (`UniformPrimal` and `UniformDual`, 4/2 and 6/3), 1D map `x = s + 0.1 sin(3 s)`, 2D
map with shear 0.3 and distortion 0.2 (grid lines down to 66 degrees), 3D with shear 0.3 and
distortion 0.15.

- **Star against true dual cochains:** order 2 (4/2) and 3 (6/3) in the rows next to a wall, 4 and 6
  in the middle half, for 0-, 1- and 2-forms in 2D with cross terms and both stencils; symmetric in
  `P` to round-off (1e-15 to 1e-14).
- **0-form problems** (`-Lap u + u = f`), rates at the finest pair:

  | | 1D | 2D `'ma'` / `'col'` | 3D `'ma'` / `'col'` |
  |---|---|---|---|
  | `UniformPrimal` 4/2, Dirichlet | 2.9 | 3.0 / 3.0 | 3.0 / 2.9 |
  | `UniformPrimal` 4/2, Neumann | 3.3 | 3.0 / 3.0 | 3.2 / 2.9 |
  | `UniformPrimal` 6/3, Dirichlet | 4.0 | 3.9 / 3.9 | 4.1 / 3.9 |
  | `UniformPrimal` 6/3, Neumann | 4.0 | 3.9 / 3.9 | 3.7 / 4.0 |
  | `UniformDual` 4/2, Dirichlet | 3.0 | 3.0 / 3.0 | 2.9 / 2.7 |
  | `UniformDual` 4/2, Neumann | 3.3 | 3.0 / 3.0 | 2.8 / 2.8 |
  | `UniformDual` 6/3, Dirichlet | 3.9 | 3.8 / 3.8 | 3.9 / 3.8 |
  | `UniformDual` 6/3, Neumann | 3.9 | 3.7 / 3.7 | 3.7 / 3.7 |

  Dual-hosted 0-forms in 1D, with ordinary de Rham data on the dual side: 3.1 to 3.2 and 3.9 to
  4.0 for Dirichlet and Neumann data. The `UniformDual` tables have larger errors than
  `UniformPrimal` at the same N: 5 to 10 times at 4/2 and 20 to 30 times at 6/3 (3D, N = 40:
  6.8e-5 against 3.4e-6), where their wall block is also the widest.
- **1-form problem** (curl curl + mass in 2D, essential tangential data, nonzero at the walls): max
  norm 1.9 to 2.0 (4/2) and 2.9 to 3.2 (6/3); root mean square 2.4 and 3.5. The half order between
  the two norms says the error sits in a layer of a few cells at the walls with the amplitude of the
  wall rows, and the solve does not smooth it as it does for 0-forms. This is the open `Sbp` item of
  `TODO.md` (1.9 to 2.4 and 3.0 there), now seen with cross terms and with both stencils. A likely
  reason, not proven: the wall-normal component of a 1-form next to a wall is controlled by the
  mass term alone (curl does not see its normal variation), so its wall-row error is not divided by
  a second difference.
- **Weak boundary term:** `P_0^T d~ F + d^T P_1^T F = sum_a (B_a^T (x) prod_{b != a} Hn_b S~_b) F_a`
  to round-off (7e-16): the natural data of the weak form are ordinary de Rham integrals over the
  boundary dual cells, weighted by the tangential pairing.
- **Nested codifferential:** with the wall rows of the forward star as natural data, the nested
  `star^{-1} d~ star` equals `-M0^{-1} d^T M1` at interior vertices to round-off (4e-16) and differs
  at wall vertices by the boundary flux term (O(1)), as it must. The nested Neumann problem, with
  the wall rows overridden by the data, is `d^T M1' d` with the wall-point weights dropped: it
  converges at 2.8 to 2.9 (4/2) and 3.0 to 3.6 (6/3) and with cross terms it is not symmetric (5e-3 to
  2e-2 relative). The symmetric weak form `d^T M1 d` with the boundary term on the right-hand side
  is the form to document for natural data.
- **Sizes:** widest wall rows per table (rows x columns): `S~` as in 6.4; vertices to points 4 x 5,
  5 x 7, 4 x 5, 8 x 11; points to vertices 5 x 7, 7 x 10, 5 x 7, 10 x 13. Minimum cells per bounded
  axis 10, 14, 10, 18 (`UniformPrimal` 4, 6; `UniformDual` 4, 6), the same as `Sbp`.

### 6.7 Polynomial geometries

2D periodic map sampled as a continuous piecewise polynomial of degree 1 to 5 (`polynomial.py`),
errors against the cells of that geometry:

| metric source | star of 1-forms, order 4 / 6 | 0-form problem, order 4 / 6 |
|---|---|---|
| analytic map | 3.98 / 5.97 | 3.99 / 5.99 |
| degree 1, element Jacobian | 1.0 / 1.0 | 1.1 / 1.1 |
| degree 1, grid differences (`grid_jacobian`) | 2.0 / 2.0 | 2.0 / 2.0 |
| degree 1, differences of the vertex lattice | 2.0 / 2.0 | 3.99 / 5.98 |
| degree 2, 4, 5, grid differences | 3.98 / 5.97 to 6.01 | 3.99 / 5.98 |
| degree 3, grid differences | 3.98 / 5.97 | 3.99 / 5.7 (9.4e-10 against 7.1e-10 at N = 128) |
| degree 3, element Jacobian | 3.95 / 3.2 | 3.3 / 3.1 |

- The plan expected `grid_jacobian()` to keep the order on low-degree geometries. **On degree 1 it
  does not:** the differences sample the piecewise-linear map between vertices, where it is a
  two-point average, and the star drops to order 2. Differencing the vertex positions with a wider
  interpolant restores orders 4 and 6 for 0-form problems only; for forms of degree 1 and above the
  straight-sided cells themselves are second-order approximations of the smooth cells, and the star
  between true cochains of the piecewise-linear geometry is order 2 whatever metric is used.
- From degree 2 on, `grid_jacobian()` gives the rates of the analytic map on these grids, with the
  same star errors and 0-form errors within a factor of 2 at order 6. The
  element Jacobian does not (degree 3 at order 6: 3.1), so the metric must come from
  `grid_jacobian()`, as decided.

### 6.8 Not tested

MPI, bundle-valued forms, tensor materials at walls, the boundary star, piecewise-constant
materials, the nested Dirichlet problem for dual-hosted forms in more than one dimension, order 6
in 3D beyond N = 48 (periodic) and N = 40 (walls).

## 7. The metric on the dual side (step 1 of `plans/TODO-dual-collocation-star.md`, 2026-12-16)

`dual.py` (`results-dual.txt`) builds the star from the dual side: for the primal k-cells
spanning the axes `A`, `star~ = prod_{a in A} S_int,a^-1 E^T T~ G~` with `G~ = prod St` along
the other axes, `T~` the point stencil of `kappa~ = kappa^-1` (pointwise) and `S_int` the rows
of `S` at the interior points. The wall points of the argument (natural data) enter only
through the cross terms of `T~`. It is symmetric in the cross pairing restricted to the
interior dual dofs, `P_int star~ = M~`, by construction. Order 2 (the metric-averaged dual
side) is modelled by the same construction with `S = St = 1`.

### 7.1 Tables

`S_int` is square and banded: condition numbers 1.20, 1.56 (`UniformPrimal` 4, 6), 3.71, 7.58
(`UniformDual`), spectra in [1.00, 1.17], [1.00, 1.33], [0.56, 1.54], [0.59, 2.16] with
imaginary parts up to 0.21. A fixed Chebyshev polynomial reaches 1e-14 for every N from the
minimum cells with 14, 20, 28 and 57 terms (`S~`: 26, 27, 25, 34);
`generate_sbp_star.interior_chebyshev()` builds them and the report prints them. No new wall
blocks are needed.

### 7.2 Periodic maps

Rates 3.85 to 3.99 (order 4) and 5.62 to 5.99 (order 6) for every degree in 2D (N 16 to
128) and 3D (N 8 to 32), all three stencils; symmetric in `P` to round-off. The round trip
`star~ star - 1` with the primal-side star is round-off for `k = 0, n` and of the order of the
stars for the others: the two sides are different stars of the same order.

### 7.3 Walls

| | wall rows (max norm) | middle half |
|---|---|---|
| 1D, all four tables | 2.0 / 3.0 | 4 / 6 |
| 2D, `k = 1, 2`, three stencils | 1.8 to 2.2 / 3.0 to 3.5 | 4 / 6 |
| 3D, `k = 1, 2, 3` | 1.7 to 2.3 / 2.7 to 3.4 | 4 / 6 (pre-asymptotic) |

- Symmetric in the interior pairing to round-off in every case.
- The natural data are needed: with zero wall values the error stays O(1) next to the walls
  (2e-2 to 2.6e-1, no convergence) as soon as there are cross terms. Zero values on the
  box edges and corners only (faces exact) change nothing measurable.
- Positivity (2D N = 20, six maps down to 12 degrees; 3D N = 8): the dual-side `Averaged`
  stencil is positive on every map tried, with a margin at least that of the primal side
  (smallest scaled eigenvalue over that of `kappa~`: 1.03 to 1.48 against 1.00 to 1.09).
- Dual-hosted 0-form problem `(-Lap + 1) u = f` with Dirichlet data at the wall points,
  built only from dual-side stars (`d~^T P star~ d~ + P star~`, symmetric to round-off):
  periodic 3.98 / 5.96; walls 2.8 to 3.0 / 3.8 to 3.9 in 2D and 2.6 to 3.0 / 3.7 to 3.8 in
  3D, the rates of the primal-side 0-form problems (section 6.6).
- Polynomial geometries: as for the primal side (degree 1 caps at 2; degree 3 through grid
  differences keeps 4 / 6; element Jacobians lose order 6).

### 7.4 Maxwell: the walls break the energy balance at orders 4 and 6

`dB/dt = -d E`, `dD/dt = -d~ H`, `H = star B` (primal side, the pair of 2-cells),
`E = star~ D` (dual side, the pair of 1-cells), PEC walls (`E = 0` on the wall edges).

- **Periodic axes:** the energy `(<B, H>_P + <E, D>_P) / 2` is conserved to round-off in 2D
  and 3D at both orders (relative rate 0 to 2e-14); no Krylov solve. The plan's motivation
  holds there.
- **Walls, orders 4 and 6:** the energy is not conserved (relative rate 1e-3 to 4e-2 at a
  random state, every table, 2D and 3D), the 2D cavity eigenvalues are complex (imaginary
  parts up to 3e-3 of the largest), and they converge at 2.1 to 2.9 at best, 5 to 270 times
  less accurate than the primal-side-only scheme (rates 3.9 to 7.5) at N = 32. Removing the dual
  cells of the wall edges from `D` (the right treatment at order 2) makes the eigenvalues stop
  converging at orders 4 and 6.
- **Cause:** the adjointness of `d` and `d~` in the pairing,
  `P^T d~ + d^T P^T = boundary term`, uses the full pairing, whose wall points carry the
  weight `Hc` of the wall point (0.05, 0.13, 0.15, 0.41 on the four tables). The dual-side
  star is symmetric only in the pairing without the wall points: a rank argument shows that a
  map from `N + 2` point values to `N` cell integrals cannot be symmetric in the full pairing,
  and the only left inverse of `S` that is (the `Hc`-weighted least squares with the metric
  inside) is the primal-side star itself, a CG solve. The energy then picks up
  `<E, P_wall^T dD_wall>`, the normal part of `curl H` at the wall points times the wall
  weight. (An earlier version of this section said that staggered SBP tables with zero wall
  weight do not exist. That search divided by the zero weight and skipped every candidate;
  such tables exist, see 7.6.)
- **Order 2:** the wall points have zero weight (`Hc = 0` there, half cells), the dual-side
  star is symmetric in the full pairing, and with the dual cells of the wall edges removed from
  `D` the energy is conserved to round-off in 2D and 3D. The norm-adjoint wall rule ('b')
  is the symmetric one; reading the wall point ('a') is not (asymmetry 0.3).
- Cost: in 3D (N = 16, order 4) `E` from `D` by the primal side takes 33 CG iterations with
  `M1` (no preconditioner); the dual side one sparse product and 14 Chebyshev terms.

### 7.5 Order 2

Periodic 1.99 / 2.00 (`k = 1, 2`), symmetric. Walls with rule 'b': `k = 2` order 2, `k = 1`
first order in the rows next to a wall (the half cells; second order in the middle), dual
0-form Dirichlet problem 1.97. Positivity as on the primal side.

### 7.6 A wall closure with zero weight at the wall points (`zero_wall.py`)

Chris chose (J.12 (c)) to study a wall closure before building the dual side. The lead: SBP
pairs whose wall points carry no weight (`Hc_wall = 0`) and no derivative (row 0 of `Q` is
zero), as at order 2. Then `S` enters every pairing only through its interior rows `S_int`,
and `Hc Dc + (Hn Dn)^T = B` still holds.

- **Tables.** The conditions of `generate_sbp_star.conditions()` plus `Hc_0 = 0`, `Q[0, :] = 0`,
  with the generator's floors (weights 0.05, smallest eigenvalue of `A` 0.1) and one more (real
  parts of the eigenvalues of `S_int` and `S~` at least 0.25, for the Chebyshev solves):
  UniformPrimal order 4 block 4 x 5 (1 free), UniformDual order 4 block 5 x 6, UniformPrimal
  order 6 block 6 x 8. Stiffness 5.43 / 5.43 / 6.15, slightly below the generator's tables.
  UniformDual order 6 has none up to 9 x 12 with the `S` floor; without it 8 x 10 meets the
  other floors only with stiffness 484 (generator 6.16), so it is left out. The interpolations
  follow the generator's rule with the wall point left out (row 0 of `Hc Ixc` zero,
  `Ixc[0] = e_0`): degree `p - 1`, norm 1. `S_int` conditioning 1.3 / 7.9 / 5.1
  (generator 1.2 / 3.7 / 1.6).
- **Adjointness:** `P^T d~ + d^T P^T` vanishes with PEC walls in the full pairing to round-off
  (generator tables: 8e-2 relative), as intended.
- **Energy:** exact (0 to 2e-14, 2D and 3D, all three tables) once the dual-side star also
  treats the PEC wall vertices symmetrically: the point values `g = G~ D` of the tangential
  components at those vertices are replaced before the point stencil, either by zero
  ('dual-pec') or by the values that make the tangential `E` vanish there, `(T~ g)_w = 0`
  ('dual-schur', a Schur complement of `T~`, symmetric because `H T~` is). Then
  `P mask star~ = G~^T mask (H T~)_schur mask G~` is symmetric whatever `S~` does at the wall.
  Without it ('dual-kept') the energy still drifts (1e-4 to 5e-3). With the generator's tables
  neither rule conserves energy.
- **Accuracy: the energy-exact scheme converges at first order.** 2D TE cavity eigenvalues,
  N = 12 to 32: 'dual-schur' 0.4 to 1.2 on all tables (error 5e-3 to 1e-2 at N = 32), against
  'dual-kept' with the generator's tables 2.6 to 2.9 (not conservative) and the primal-side CG
  3.8 to 7.5. 'dual-pec' and 'dual-schur' give the same eigenvalues to all digits: their
  difference is a discrete gradient, which the curl removes. For a smooth PEC field the
  'dual-schur' map `D -> E` is second order next to the walls ('dual-pec' O(1)), but the
  eigenvalues follow the consistency of the whole operator, and the dual side is not
  variational: the primal side's wall errors enter the eigenvalues squared, the dual side's
  linearly.
- **The new tables elsewhere** (`results-zero-wall.txt` B to D): middle rates unchanged, wall
  rows 2 / 3 as before with errors 1 to 5 times larger; the primal-side TE eigenvalues
  converge at 3.3 to 5.3 instead of 4.0 to 7.5; positivity margins of the dual side drop to
  those of the primal side; scalar problems keep their rates (3 / 4) with errors up to 6 times
  larger (the UniformPrimal order-4 dual-hosted problem is slightly better).
- **Conclusion:** a zero-wall-weight closure removes the cause found in 7.4 and makes the
  mixed-side Maxwell scheme energy-exact, but only at first-order eigenvalue accuracy, worse
  than both today's non-conservative dual side and the primal-side CG. It is not worth
  building. Open alternatives, not studied: a closure that keeps PEC in the dual cells'
  integrals (a wall rule of `S~` that is local at the wall vertex is incompatible with degree
  2 there, `c_1^2 = 0`), or the primal side for the pairs that touch PEC walls.

## References

Fetched or confirmed by search in this session unless marked (m), which are cited from memory.

- I. Ambartsumyan, E. Khattatov, J. Lee, I. Yotov, Higher order multipoint flux mixed finite element methods on quadrilaterals and hexahedra, arXiv:1710.06742.
- W. Barham, Y. Güçlü, P. J. Morrison, E. Sonnendrücker, A mimetic discretization of the macroscopic Maxwell equations in Hamiltonian form, arXiv:2108.07385.
- J. E. Castillo, J. M. Hyman, M. J. Shashkov, S. Steinberg, High-order mimetic finite difference methods on nonuniform grids, ICOSAHOM'95, Houston J. Math. (1996), https://www.math.uh.edu/~hjm/june1995/p00347-p00362.pdf
- L. Codecasa, B. Kapidani, J. Schöberl, M. Wess, A higher-order dual cell method for time-domain Maxwell equations, arXiv:2604.13921.
- P. Colella, M. R. Dorr, J. A. F. Hittinger, D. F. Martin, High-order, finite-volume methods in mapped coordinates, J. Comput. Phys. 230 (2011), https://www.osti.gov/biblio/1034480
- M. A. Dumett, Mimetic difference schemes preserve mass, momenta and energy for systems of conservation laws in curvilinear structured grids, SDSU CSRC report CSRCR2025-04 (2025).
- S. D. Gedney, J. A. Roden, Numerical stability of nonorthogonal FDTD methods, IEEE Trans. Antennas Propag. 48 (2000) (m, title confirmed).
- R. Hiptmair, Discrete Hodge operators, Numer. Math. 90 (2001) (m).
- N. V. Kantartzis, T. K. Katsibas, C. S. Antonopoulos, T. D. Tsiboukis, Unified higher-order curvilinear FDTD-PMLs for 3-D electromagnetics and advective acoustics, COMPEL 21(3) (2002) (abstract only).
- B. Kapidani, L. Codecasa, J. Schöberl, An arbitrary-order cell method with block-diagonal mass matrices for the time-dependent 2D Maxwell equations, J. Comput. Phys. (2021), arXiv:2001.07544.
- B. Kapidani, R. Vázquez, High order geometric methods with splines: an analysis of discrete Hodge-star operators, SIAM J. Sci. Comput. (2022), arXiv:2203.00620.
- B. Kapidani, R. Vázquez, High order geometric methods with splines: fast solution with explicit time-stepping for Maxwell equations, arXiv:2302.04979.
- L. Kettunen, J. Lohi, J. Räbinä, S. Mönkölä, T. Rossi, Generalized finite difference schemes with higher order Whitney forms, ESAIM: M2AN 55(4) (2021) 1439-1460.
- K. Kormann, E. Sonnendrücker, A dual grid geometric electromagnetic particle in cell method, arXiv:2511.05032.
- K. Lipnikov, G. Manzini, M. Shashkov, Mimetic finite difference method, J. Comput. Phys. 257 (2014) (m).
- J. Lohi, Systematic implementation of higher order Whitney forms in methods based on discrete exterior calculus, Numer. Algorithms 91 (2022) 1261-1285.
- O. O'Reilly, N. A. Petersson, Energy conservative SBP discretizations of the acoustic wave equation in covariant form on staggered curvilinear grids, J. Comput. Phys. (2020), arXiv:1907.01105.
- B. Sanderse, B. Koren, Analysis of fourth-order accurate symmetry-preserving boundary conditions for the incompressible Navier-Stokes equations, ECCOMAS CFD 2010, https://ir.cwi.nl/pub/17387/17387B.pdf
- R. Schuhmann, T. Weiland, Stability of the FDTD algorithm on nonorthogonal grids related to the spatial interpolation scheme, IEEE Trans. Magn. 34(5) (1998) 2751-2754.
- V. Shashkin, G. Goyman, I. Tretyak, arXiv:2501.07323 (see the earlier survey).
- A. Srinivasan, M. Dumett, C. Paolini et al., Mimetic finite difference operators and higher order quadratures, Int. J. Geomath. 14 (2023), doi:10.1007/s13137-023-00230-z.
- R. W. C. P. Verstappen, A. E. P. Veldman, Symmetry-preserving discretization of turbulent flow, J. Comput. Phys. 187 (2003) (m; the construction was checked through Sanderse and Koren).
- Z. Xie, C.-H. Chan, B. Zhang, An explicit fourth-order orthogonal curvilinear staggered-grid FDTD method for Maxwell's equations, J. Comput. Phys. 175 (2002).
- Castillo and Grone, Corbino and Castillo, Boada et al., Palha et al., Rufat et al., Thuburn and Cotter: as in the theory page.

## Files

- `star1d.py`, `results-1d.txt`: 1D periodic map; diagonal, reduction, symmetrized and cross-paired stars.
- `star2d.py`, `results-2d.txt`: 2D periodic skewed map; the two versions of `T`, Poisson, Maxwell eigenvalues, positivity, the affine case. `--quick` runs smaller grids.
- `walls1d.py`, `results-walls1d.txt`: 1D bounded map with the 4/2 SBP block.
- `axis.py`, `colloc.py`: shared code of section 6 (per-axis operators from `tools/generate_sbp_star.py`; stars, pairings and exact cochains in 1 to 3 dimensions).
- `periodic.py`, `results-periodic.txt`: periodic maps in 2D and 3D, every degree, orders 4 and 6, materials, positivity, stiffness, the periodic pairing solve.
- `walls.py`, `results-walls.txt`: the four wall tables; 1D to 3D with cross terms, nested forms, positivity at walls.
- `polynomial.py`, `results-polynomial.txt`: metric sources on piecewise-polynomial geometries.
- `dual.py`, `results-dual.txt`: the metric on the dual side (section 7): tables, periodic and wall rates,
  natural data, positivity, dual-hosted problems, Maxwell energy and eigenvalues, order 2 (about 5 minutes
  per section, sections run separately: `python3 dual.py C`).
- `zero_wall.py`, `results-zero-wall.txt`: SBP tables with zero weight at the wall points, the
  energy-exact PEC rules of the dual side, and their accuracy (section 7.6; `python3 zero_wall.py E`).

The three new scripts take `--quick` and run single-threaded in 10 to 30 minutes each
(`OMP_NUM_THREADS=1`; threaded BLAS is much slower on these many small products).
