# Fourth-order Hodge stars on curvilinear grids: study (2026-12-09)

Question from Chris: can the metric-averaged or the Codecasa (discrete geometric) star be taken from
second to fourth order, and does the electrodynamics (FDTD, Yee-like) or diffusion literature have
other fourth-order stars for curvilinear grids?

Offline study, not part of the build or tests. It builds on `docs/theory/hodge-star-constructions.md`
and on `../sbp-norm-star/FINDINGS.md` and does not repeat them. Scripts and their output are in this
folder (NumPy only; run each with `python3 <script>`). The plan that follows from it is
`TODO-cross-paired-collocation-star.md`.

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

3D, forms of degree 2 in 3D, walls in 2D with cross terms (needs wall rows for the interpolation;
with the "mean of the two orders" form any one-sided interpolation keeps the symmetry, but the wall
accuracy of its transpose is open), order 6, materials, MPI. The `col` positivity argument is
dimension-independent; the measurements are 2D.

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
