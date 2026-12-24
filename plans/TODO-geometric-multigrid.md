# Plan: geometric multigrid

This file is a plan, not documentation. It says which solvers DecLib++ and
GEMINA-DEC have today, which problems geometric multigrid is wanted for,
what a small study measured about them, the design (grid hierarchy,
prolongation and restriction, coarse operators, smoothers, cycles, the
nonlinear cycle, eigenvalue problems), how it is tested and documented,
the order of work, and the questions to decide (section S). The file stays
in `plans/` as a record when the work is done.

Scope, as requested (Chris, 2026-12-24): geometric multigrid for DecLib++,
on rectilinear and mapped grids, with and without boundaries, with
prolongation and restriction operators and smoothers. Among the smoothers,
patch-based methods for the saddle point problems of multiphysics
applications come first, and standard smoothers for scalar elliptic
problems are needed too. The solvers it is for: efficient linear solvers
for Newton's method in GEMINA-DEC's energy conserving time integrators,
nonlinear multigrid that solves those implicit problems directly, and
efficient solvers for the Hodge Laplacian and its eigenvalue problem. The
ideas and references of section 3.3 of the FY27 early career proposal
(MG-DEC) are the starting point; section U lists them.

**Status: open.** Nothing is built. The 20 questions of section S wait for
Chris; each has a suggested default. Steps run one at a time on Chris's
go, each as its own pull request.

**Requirement for every step** (Chris, 2026-12-17 and 2026-12-23): every
new operator is written in the stencil language (or lowered to it) and is
differentiable in all its inputs. Here that covers the transfer operators
and anything else that is an operator. Smoothers and cycles are solvers,
not operators: following the decision on the differentiability plan
(2026-12-13, no differentiable solver nodes), they are not differentiated,
but they must solve transposed systems (`solve_transpose`), which adjoints
need (section O).

The statements marked "measured" come from a small offline study written
for this plan (NumPy and SciPy, not library code), in
`tools/studies/multigrid/`:

- `dec2d.py`: a 2D cubical complex, periodic or with walls (uniform primal
  cells, half dual cells), `d`, diagonal stars, the transfer operators of
  section E built from one-dimensional tables, the smoothers of sections G
  and H, and a V-cycle;
- `identities.py`: the identities of the transfers;
- `study_linear.py`: convergence factors and Krylov iteration counts for
  the model problems of section B on 24 to 128 cells per axis;
- `study_fas.py`: one implicit midpoint step of the nonlinear shallow
  water equations, by the nonlinear cycle and by Newton's method;
- `results/`: their output.

The numbers are those of the study's operators, not of the library. The
study is 2D, on rectilinear grids, on one process, with the diagonal star
unless stated. What it did not cover (3D, non-orthogonal maps, the wall
closures of high-order stars, several ranks) is measured with the library
in the step that builds it; section C.9 lists these gaps.

Contents

- A. What exists now
- B. The problems the solvers are for
- C. What the study measured
- D. Design: the grid hierarchy
- E. Design: prolongation and restriction
- F. Design: coarse operators
- G. Design: point, line and auxiliary-space smoothers
- H. Design: patch smoothers
- I. Design: cycles and their place in the solvers
- J. High-order stars
- K. Newton's method in GEMINA-DEC's implicit integrators
- L. Nonlinear multigrid
- M. The Hodge Laplacian and its eigenvalue problem
- N. Walls, layouts and mapped grids
- O. Stencil language, transposes, parallel runs, devices
- P. Interface
- Q. Tests, benchmarks and documentation
- R. Order of work
- S. Decisions
- T. Not in this plan
- U. References

---

## A. What exists now

**Solvers in DecLib++.** `LinearSolver` wraps one PETSc `KSP` around a
`LinearProblem` (an operator, a block operator or an affine composed
operator; essential conditions eliminated; natural data moved to the
right-hand side; null spaces; `solve_transpose`). Matrices are assembled
(`MATAIJKOKKOS`, `MATNEST` for block systems) or matrix-free
(`LinearSolverOptions::matrix_free`: the shell as `Amat`, an assembled
operator as `Pmat`). Block systems get `PCFIELDSPLIT` with splits named
after the components, nested splits, and Schur factorizations with a user
operator for the Schur complement (`schur_complement()` builds the exact
one when the first diagonal block is diagonal). `NonlinearSolver` wraps
`SNES` around `sigma S x + tau F(x) = b` with exact, matrix-free,
finite-difference, approximate and piecewise Jacobians, a preconditioner
operator or builder that follows the iterate, and a safeguarded Anderson
iteration on a `SNESSHELL`. `EigenSolver` wraps SLEPc with shift-and-invert
and a direct factorization of `A - sigma B`, also for mixed pencils.

**No multigrid of any kind.** The preconditioners in use are PETSc's
defaults (ILU, block Jacobi in parallel), Jacobi, direct solves, and in
GEMINA-DEC algebraic multigrid (`PCGAMG`) for the Hodge Laplacian. There
is one grid per manifold: no hierarchy, no operator between two grids.
`TODO.md` asks for preconditioners in four items: mass inverses on maps
and shared factorizations in `EigenSolver` (section 2), the
stage-diagonal preconditioner helper and the default eigen factorization
(section 9).

**What the design can lean on.**

- `stag::Topology` owns a `DMStag`; every form space derives a compatible
  layout from it, so one decomposition serves all forms of a grid. Dual
  cells are stored on the primal cells they cross. `Options::ownership`
  builds a grid with a given decomposition.
- Layouts of a bounded axis (`AxisLayout`): `UniformPrimal` (half dual
  cells at walls), `UniformDual` (primal cells of width `3h/2` at walls),
  `ShiftedDual` and `ShiftedBoth` (vertices moved next to walls for the
  symmetric closures of high-order stars). `AxisGrid` gives every position
  and width in kernels.
- Geometries: `RectilinearGeometry`, `AnalyticGeometry` (a map given as a
  function, also separable and orthogonal ones), `PolynomialGeometry`
  (continuous coordinates of degree 1 to 3). Materials are functions, cell
  fields or forms.
- Hodge stars: diagonal; high order on rectilinear grids (`Pam`, `Full`,
  `Sbp`); Galerkin with the Whitney or the mimetic Galerkin difference
  (MGD) basis; discrete geometric; metric averaged; collocation. One
  direction of each non-diagonal star is a sparse stencil, the other a
  solve.
- Boundaries: essential conditions are constrained values (identity rows
  after `apply_essential()`); natural data live in the ghost layer of a
  form (the extended dual boundary cells) and enter operators as an affine
  part.
- Operators: the capability contract (action, transpose, assembly, and for
  nonlinear operators Jacobians and their transposes), composed operator
  graphs, block operators on multi-forms, and the stencil representation
  that compiles graphs to Kokkos kernels and assembles their Jacobians
  with generated fill kernels. An access of the representation is
  `field(p + offset)` on one grid: there is no access across two grids.
- `src/stag/tensor_solve.*`: exact banded solves along grid lines, also
  distributed, for tensor-product matrices.
- `src/stag/mgd_basis.hpp`: the nodal and edge functions of the MGD
  basis, with their shifted stencils at walls.
- The PETSc cache of the cloud environment and of CI carries SLEPc, MUMPS,
  hypre and ParMETIS.

**PETSc's own pieces.**

- `PCMG` runs V, W and full cycles from given level operators,
  interpolations, restrictions and level smoothers (any `KSP` and `PC`),
  and applies the transposed cycle when the smoothers can. `SNESFAS` is
  its nonlinear counterpart.
- `DMStag` has interpolation and restriction matrices for every stratum
  and any integer factor (`stagmulti.c`). They are host `AIJ` matrices,
  they are not built to commute with `d`, and they know nothing of dual-hosted forms, wall
  layouts or natural data. This plan builds its own (section E).
- `PCPATCH` (Farrell, Knepley, Mitchell and Wechsung) builds its patches
  from the topology of a `DM` and a `PetscSection`; it is written for
  `DMPlex`. `PCASM` takes arbitrary index sets, with one `KSP` and one
  matrix per subdomain on the host: usable to check a small case, far too
  slow for one patch per vertex. This plan builds its own patch smoother
  (section H).
- hypre's AMS and ADS (auxiliary-space algebraic multigrid for
  `H(curl)` and `H(div)`) need the discrete gradient and curl, which are
  `d` here. They are a baseline to compare with (section Q), on the host.

**GEMINA-DEC.** Its implicit solves are:

- diagonally implicit Runge-Kutta stages `Y - h F(Y) = R`: Newton with
  the assembled linearization or Jacobian-free Newton-Krylov with the
  sparse approximate linearization as the preconditioner matrix, GMRES
  with ILU (block Jacobi in parallel), or a field split by component;
- the energy-conserving collocation methods of Cohen and Hairer
  (`energy-conserving`; one stage with a Gauss node is the average vector
  field method): `solver: newton` solves the stacked stages
  `K - Phi(K) = 0` by Jacobian-free Newton-Krylov with **unpreconditioned**
  GMRES (its `TODO.md` item T2 asks for a preconditioner); `picard` and
  `sweeps` iterate the stage equations and contract by `omega dt / 2`,
  `omega` the fastest frequency on the grid, so they need
  `omega dt < 2`; the default tolerance is `1e-12`, since the energy is
  conserved only to the tolerance of the solve;
- the Hodge Laplacian model: CG with `PCGAMG`, and for the mixed form
  FGMRES with a Schur field split, Jacobi on sigma and CG with `PCGAMG`
  on the Schur complement; eigenvalue runs through `EigenSolver`;
- steady runs through `SNES`.

Its models (thermal shallow water in Lie-Poisson and curl form,
compressible Euler, Maxwell, Hodge Laplacian, advection) are built from
one YAML file on one mesh; every model has a linearization as a block
operator (`LinearizableSystem`), exact, piecewise or approximate.

## B. The problems the solvers are for

Notation: `*_k` the star on `k`-forms, `d` the exterior derivative,
`delta` the codifferential, `sigma` a nonnegative number (a mass term,
`1 / dt^2` up to constants), `n` the dimension.

1. **Scalar elliptic problems.** `d^T *_1 d` on 0-forms and its mirror
   on `n`-forms, with a mass term, materials, tensors and mapped metrics;
   hosted on the primal or on the dual complex (vertex-centred or
   cell-centred unknowns). They arise as Poisson and Helmholtz problems,
   implicit diffusion, and Schur complements of wave systems.
2. **Curl-curl and grad-div problems.** `sigma *_k + d^T *_{k+1} d` on
   `k`-forms, `0 < k < n`: an implicit Maxwell step with the magnetic
   field eliminated through Faraday's law, and the flux equation of an
   implicit wave step with the density eliminated through its
   conservation law. The second term has the large kernel `range(d)`,
   and for a large time step `sigma` is small against it, so point
   smoothers cannot work (section C.3).
3. **The Hodge Laplacian** `d delta + delta d` on `k`-forms, eliminated
   or in mixed form with `s = delta u`, with weights (materials) that
   differ between degrees, and harmonic forms in its kernel.
4. **Its eigenvalue problem**, `L u = lambda u`: the smallest
   eigenvalues, or those nearest a target.
5. **Saddle point systems of implicit time steps.** The linearization of
   a midpoint or collocation step of a Hamiltonian model about a state
   is `I - (dt/2) L`, `L` a skew operator composed with the Hessian of
   the energy, plus advection and dissipation. For waves it has the
   block form
   `[[M_u (1 + eps Q), -a d^T *], [a * d, M_h]]`
   on a flux and a density, `a = dt/2`, `Q` the skew Coriolis operator.
   Maxwell, the thermal shallow water equations, compressible Euler and
   their extensions all contain it. With several stages the stage
   systems are coupled by the collocation matrix.
6. **The nonlinear stage equations themselves**, solved without a global
   Jacobian.

Robustness is wanted in four directions (the proposal's "order,
resolution and parameter robust"): the number of cells, the order of the
stars, the parameters (`sigma`, the wave Courant number, the Coriolis
term, material contrasts, cell aspect ratios, the distortion of a map),
and the kind of boundary.

## C. What the study measured

Factors are asymptotic residual reductions per cycle, measured on a
random error after null space components are removed; iteration counts
are for a relative tolerance of `1e-8`. Unless stated the cycle is
V(1,1), coarse operators are rediscretized, the coarsest grid has 4 cells
per axis and is solved exactly. All counts and factors below were the
same on every size run (32 to 128 cells per axis; 24 to 96 in C.4) to the
digits shown, unless a range is given.

### C.1 The transfers commute, also at walls

For the transfers of section E, on periodic and bounded grids, orders 2
and 4, all of these hold to round-off (`identities.py`): `d P = P d` on
the primal complex; `d R = R d` and `R P = 1` for the canonical
restriction; `d P~ = P~ d` on the dual complex; the adjoints `P^T`
commute with the dual `d`; `P` keeps constant 0-forms and the total of
`n`-forms. On the dual complex at a wall this needs the right closure: the
dual complex has one more vertex there, the extended boundary cell that
holds natural data. Mirroring the interior stencil instead broke
`d P~ = P~ d` by 0.25 to 0.5 in the first rows.

Also to round-off: `P^T (d^T * d) P = d^T (P^T * P) d`. The Galerkin
coarse operator of an operator built from `d` and stars is the same
operator with the coarse star `P^T * P` (section F).

### C.2 Scalar problems

Vertex unknowns (0-forms), the same with periodic axes, essential and
natural conditions:

| Smoother | Rediscretized | Galerkin |
|---|---|---|
| Jacobi (0.8), V(1,1) | 0.37 | 0.37 |
| Jacobi (0.8), V(2,2) | 0.17 | 0.14 |
| Chebyshev of degree 2 on Jacobi, V(1,1) | 0.16 | 0.10 |
| Chebyshev of degree 3, V(1,1) | 0.11 | 0.064 |
| Chebyshev of degree 2, cubic `P`, `R = P^T` | 0.07 | |

Cell-centred unknowns (dual 0-forms, or `n`-forms through the star),
Chebyshev of degree 2:

| Transfers | Rediscretized | Galerkin |
|---|---|---|
| `P` piecewise constant, `R = P^T` | 0.16 to 0.22 | 0.74 to 0.88 |
| `P` linear between cell centres, `R` the sum over children | 0.16 | |
| `P` linear, `R = P^T` | 0.23 | 0.07 |

The piecewise constant prolongation is the adjoint of the canonical
restriction of the primal `n`-forms. It works with rediscretized coarse
operators and fails with Galerkin ones (the known factor 2 of
cell-centred multigrid, which Wang, Sun and Zhu repair with a scaling).
The linear prolongation between dual vertices works with both.

Anisotropic cells, `rho = hx / hy`, Chebyshev of degree 2, V(2,2):

| `rho` | Coarsening both axes | Coarsening only the short direction |
|---|---|---|
| 1 | 0.09 | 0.36 to 0.62 |
| 4 | 0.64 | 0.05 to 0.10 |
| 16 | 0.94 | 0.03 |
| 64 | 0.89 to 0.95 | 0.03 |

### C.3 Curl-curl with a mass term

`sigma *_1 + d^T *_2 d` on 1-forms, `sigma` from 1 down to `1e-6` (the
domain has length 1), periodic axes, essential and natural conditions:
every entry was the same for all of them.

| Smoother | Factor per V(1,1) | CG iterations |
|---|---|---|
| Jacobi, Chebyshev on Jacobi | 0.998 to 1.000 | |
| Hiptmair (Jacobi, then Jacobi on the potential through `d`) | 0.37 to 0.38 | 9 |
| Vertex star, additive, weights 1/2, damping 1/2 or 2/3 | 0.52 to 0.75 | 20 to 24 |
| Vertex star, Chebyshev of degree 2 on the additive sum | 0.35 | 9 |
| Vertex star, coloured multiplicative (4 colours) | 0.245 | 7 |

An additive star sweep with the partition weights alone (1/2 per edge)
does not smooth at all: the highest solenoidal mode has the eigenvalue 2,
so its error only changes sign. It needs damping or a Chebyshev
polynomial around it.

### C.4 The Hodge Laplacian of 1-forms

With the mass added so that the operator is nonsingular. Eliminated form
`d^T *_2 d + *_1 d *_0^{-1} d^T *_1`, Chebyshev of degree 2 on Jacobi:

| Stars | `P` of order 2, rediscretized | order 2, Galerkin | order 4, rediscretized | order 4, Galerkin |
|---|---|---|---|---|
| uniform | 0.16 | 0.61 to 0.84 | 0.20 to 0.23 | 0.16 to 0.22 |
| a conformal factor between 0.5 and 1.5 (an orthogonal map) | 0.25 to 0.27 | 0.76 to 0.85 | 0.34 to 0.35 | 0.33 to 0.41 |
| a weight on `*_1` between 0.1 and 1.9 | diverges | 0.93 | diverges | 0.93 |
| a weight on `*_1` that jumps from 1 to 100 | diverges | 0.996 to 0.998 | diverges | 0.99 |

Three findings:

- On a uniform grid with the diagonal star the eliminated operator is the
  scalar Laplacian of every component (the blocks agree to round-off), so
  point smoothers work.
- The prolongation of order 2 (Whitney forms) is exact for `d` but only
  first order along an edge, which the codifferential sees: on a smooth
  irrotational 1-form its Galerkin energy of the `d delta` term is 2.000
  times the rediscretized one. Galerkin coarse operators of an eliminated
  Hodge Laplacian need the prolongation of order 4 (ratio 1.02).
- With weights that differ between the two terms the eliminated form
  defeats every smoother tried, the vertex star included (0.77 to
  divergence): where one term dominates, its kernel is a near kernel, and
  the two kernels (gradients, and the co-closed fields around a face)
  live on different patches.

The mixed form on `(s, u)`, `[[-*_0, d^T *_1], [*_1 d, d^T *_2 d]]`, with
a patch for every vertex that holds the vertex and its edges, coloured
multiplicative, as the preconditioner of GMRES:

| Stars | Rediscretized | Galerkin |
|---|---|---|
| uniform, conformal factor, smooth weight | 8 | 8 |
| weight jumping from 1 to 100 | 13 | 14 to 16 |

### C.5 The saddle point system of an implicit wave step

The midpoint rule for the linear rotating shallow water equations on a
flux (a 1-form whose `d` is the divergence) and a mass, `c` the wave
Courant number of `dt/2`, `eps = f dt / 2`; GMRES iterations with one
V(1,1). The patch of a cell is the cell and its four edges (Vanka); the
vertex star is the four edges and the four cells that touch a vertex.

| Smoother | `c = 1` | `c = 8` | `c = 64` |
|---|---|---|---|
| Jacobi | 335 to 1554 | 1900 or more | fails |
| Cell patch, additive, damping 1/2 | 15 to 16 | 31 to 36 | 36 to 47 |
| Cell patch, coloured multiplicative | 9 | 15 to 16 | 16 to 20 |
| Vertex star, additive, damping 1/2 | 15 to 18 | 22 to 25 | 23 |
| Vertex star, coloured multiplicative | 6 | 7 | 7 |

The counts are the same with `eps = 0` and `eps = 0.5`, and on 32, 64 and
128 cells. With the mass eliminated through its conservation law the flux
solves `sigma *_1 (1 + eps Q) + d^T *_2 d` with `sigma = 1 / a^2`
(problem 2): 6 to 7 iterations with the vertex star, 9 to 10 with the
Hiptmair smoother, for every `c`, `eps` and size.

The vertex star wins because the kernel of the divergence is spanned by
`d` of the vertex cochains, each supported inside one star. The rule,
used in section H: a patch must hold the support of `d` of every basis
cochain one degree down, on the complex that hosts the form.

### C.6 High-order stars

`d^T *_1 d` on 0-forms with a tensor-product star of order 4 or 6 (the
deconvolution stencils of the `Pam` variant along the edge, the matching
convolution across), periodic:

| | Order 4 | Order 6 |
|---|---|---|
| CG iterations, low-order operator with its own V(1,1) | 7 | 7 |
| CG iterations, high-order operator, the same low-order V(1,1) | 8 | 8 to 9 |
| Factor of the defect correction `x -= V_lo(A_ho x)` | 0.14 | 0.21 |
| V(1,1) on the high-order operators, Chebyshev, linear `P` | 0.16 | 0.16 |
| the same with cubic `P` | 0.048 | 0.055 |

The symbols explain the first rows: the ratio of the high-order to the
diagonal star of 1-forms lies in `[5/6, 7/6]` at order 4 and in
`[0.786, 1.242]` at order 6, so the low-order operator is spectrally
equivalent with a condition number of at most 1.4 and 1.6.

### C.7 The nonlinear cycle

One midpoint step of the nonlinear shallow water equations (no rotation,
centred transport), started from the old state, to a residual reduction
of `1e-9`, 64 cells per axis. FAS V(1,1) with a nonlinear vertex-star
smoother (one linearization of the patch matrices per sweep, a nonlinear
residual per colour); Newton with GMRES to `1e-4` and one linear V(1,1)
with the same patches per iteration.

| Amplitude, Froude number | Wave Courant number | FAS cycles | Newton steps, linear cycles |
|---|---|---|---|
| 0.5, 0.3 | 1 | 7 | 3, 8 |
| 0.5, 0.3 | 4 | 11 | 3, 12 |
| 0.5, 0.3 | 16 | 12 | 4, 19 |
| 0.5, 0.3 | 64 | fails | fails |
| 0.1, 0.05 | 64 | 11 | 3, 12 |
| 0.9, 0.6 | 4 | 12 | 4, 16 |
| 0.9, 0.6 | 16 | fails | 4, 1188 |

- Both are independent of the wave Courant number while the advective
  Courant number stays below about 5. Beyond it (rows 4 and 7) the
  Jacobian is dominated by centred advection, the patch smoother no
  longer smooths, and both methods fail or stall. Section K comes back
  to this.
- FAS converges linearly, by 0.05 to 0.24 per cycle; Newton quadratically.
  A FAS cycle costs about a linear cycle plus two rounds of patch
  linearizations, so the two cost about the same at this tolerance, and
  Newton wins at the `1e-12` of the energy-conserving methods.
- On 32 cells at Courant number 16 FAS diverged without a safeguard
  where Newton converged: the coarsest grids are too coarse for the step.
- The total mass is off by up to `6e-5` during the cycles and by `1e-13`
  at convergence, for both: in a monolithic solve mass is conserved to
  the tolerance of the solve only.
- With the cell patch FAS needed 9 and 18 cycles where the vertex star
  needed 7 and 11.

### C.8 What follows for the design

1. Transfers built from one-dimensional tables that commute with `d`,
   with the adjoint as the restriction of residuals, serve every problem
   above. Order 2 is enough except for Galerkin coarse operators of
   eliminated codifferentials.
2. Rediscretized coarse operators are the default; Galerkin ones are an
   option that keeps the form of the operator (C.1).
3. Scalar problems: Chebyshev on Jacobi; semi-coarsening for long cells
   (it won at aspect ratios of 4 and more and lost at 1; ratios in
   between were not measured).
4. `k`-forms with a kernel: vertex-star patches, coloured multiplicative,
   or the Hiptmair smoother, which costs a few operator applications and
   no patch matrices.
5. The Hodge Laplacian between degrees: the mixed form with star
   patches, the eliminated form only as a fast path.
6. Implicit wave steps: vertex stars on the monolithic system, or the
   eliminated flux problem.
7. High-order stars: multigrid on the low-order operator as the
   preconditioner.
8. Nonlinear problems: Newton with linear multigrid first; FAS second.

### C.9 What the study did not cover

3D (stars of 6, 12 and up to 27 kinds of cells, 8 colours); stars and
transfers at walls for the saddle point and mixed problems (walls were
measured for problems 1 and 2 only); non-orthogonal maps and their
non-diagonal low-order stars; the wall closures of the high-order stars;
`UniformDual` and the shifted layouts; upwind and limited transport in
the Jacobian; several stages; several ranks; devices; cost in seconds.
Every step of section R measures its part with the library before it
fixes a default.

## D. Design: the grid hierarchy

**`Hierarchy`.** A list of `DiscreteManifold` levels, the finest first,
made from the manifold the user built. Each coarser level halves the
cells of some or all axes and has its own topology (a new `DMStag`), its
own geometry and the same grid mapping. Spaces, operators and forms of a
level are ordinary DecLib++ objects of that level's manifold, so
everything that exists (stars, boundary conditions, composed operators,
the kernel compiler) works on every level unchanged.

**Coarsening an axis** by a factor of 2, by layout:

| Axis | Needs | What is nested |
|---|---|---|
| periodic | `N` even | primal vertices |
| `UniformPrimal` walls | `N` even | primal vertices |
| `UniformDual` walls | `N` odd, `N_c = (N - 1) / 2` | dual vertices (`h_c = 2h` since `h = L / (N + 1)`); the primal vertices are not |
| `ShiftedDual`, `ShiftedBoth` | `N` even, `N_c >= 6` | the regular vertices; the moved ones next to the walls are not |

The transfers of section E are built from the positions of both grids,
so they do not need nested vertices. An axis that cannot be halved again
stops coarsening while the others go on; the hierarchy ends when no axis
can be coarsened, at a requested number of levels, or at a smallest
size. A grid meant for multigrid should have `2^L m` cells per axis (or
`2^L (m + 1) - 1` on `UniformDual` axes); `Hierarchy::create` reports
the levels it found and throws only if it was asked for more than exist.

**Semi-coarsening.** Per level and axis, coarsening is switched off for
axes whose cells are long: with `h_a` the cell width of axis `a` (the
mean metric width on a map), only the axes with
`h_a <= ratio * min_b h_b` are coarsened, so that the aspect ratio falls
towards 1 on the coarser levels (C.2). The default `ratio = 2` is a
first choice between the measured 1 and 4, set with the library in
step 3. The user
can also give the list of coarsened axes per level. Line smoothers are
the alternative for anisotropy that varies in space (section G).

**Geometry of a level.**

- Rectilinear: the same origins, lengths and layouts with the coarse
  cell counts.
- Analytic: the same map on the coarse reference grid. On nested
  reference grids the coarse cells are exact unions of fine cells.
- Polynomial: the coarse coordinate field interpolates the fine geometry
  at the coarse nodes, with the same degree. The coarse cells are unions
  of fine cells only up to `O(h^(p+1))`; rediscretized coarse operators
  absorb this, and the Galerkin option (section F) uses the fine
  geometry alone.
- Materials: a function is evaluated again on the level; a cell field or
  a form is restricted with the material's own `CoefficientAverage`
  (`Material::coarsen`).
- Conditions: the regions of essential and natural conditions are
  carried to the coarse spaces. Corrections have zero essential values
  and zero natural data; the nonlinear cycle restricts both (section L).

**Decomposition.** A coarse level keeps the ranks of the fine one, a
coarse cell belonging to the rank of its first child
(`Options::ownership`). The transfer stencils cross rank boundaries
through the ghost layers, whose width must cover the transfer (1 cell
for order 2, 2 for order 4). When a rank would own fewer cells than the
stencil width, coarsening stops and the coarsest level is solved there:
by Chebyshev sweeps, or by a direct solve through PETSc (MUMPS where it
is installed, `PCREDUNDANT` otherwise). Moving coarse levels onto fewer
ranks (as `PCTELESCOPE` does) is the last step of the plan (R.11).

**Spaces.** `hierarchy->manifold(l)`, `hierarchy->space(l, type)`, and
`hierarchy->coarsen(space)` for a space with its conditions; a
`MultiFormSpace` coarsens by component, a `GlobalSpace` (scalars) is
shared by all levels.

## E. Design: prolongation and restriction

### E.1 One-dimensional tables

Everything is a tensor product of four tables per coarsened axis, built
from the two `AxisGrid`s (so from reference coordinates on a map):

- `P0`, fine primal vertices from coarse primal vertices: interpolation
  of degree `p - 1` for order `p` (2: linear; 4: four-point cubic, with
  one-sided stencils next to walls; 6: six-point). Where vertices are
  nested this is the identity on them.
- `P1`, fine primal cells from coarse primal cells: the unique partner
  with `D_f P0 = P1 D_c`. Column `J` is `D_f P0` applied to the step
  that jumps at coarse cell `J`. For order 2 each child gets half of its
  parent; for order 4 the stencil is `(1, 8, -1) / 16` and its mirror.
- `Q0`, fine dual vertices from coarse dual vertices, of the same order.
  At a wall the dual complex has a vertex on the wall, the extended
  boundary cell; it is a node of the interpolation and its value is
  natural data (zero for a correction).
- `Q1`, fine dual cells from coarse dual cells, the partner of `Q0`. For
  order 2 it is the overlap fraction of the cells, cut cells included.

These are the lowest members of the MGD family: nodal interpolation on
0-cells and the edge functions that make `d` commute, which is what
`mgd_basis.hpp` tabulates for the stars. The proposal's fallback for the
transfers (compatible Galerkin ideas on the MGD basis, R5 and RM5) is
therefore the same code at a higher order.

### E.2 Forms of every type

A primal `k`-cell of the stratum with axis set `S` gets
`P1` along the axes of `S` and `P0` along the others. A dual-hosted form
stored on that stratum (its dual cell spans the other axes) gets `Q0`
along `S` and `Q1` along the others. An axis that is not coarsened gets
the identity. Straight and twisted forms use the same tables; the grid
mapping says which complex hosts them. Bundle-valued forms are
prolonged by component (trivial connections only). Boundary form spaces
use the tables of the axes of their wall.

Properties, each a test (C.1): `d P = P d` on both complexes, with
natural data at walls; constants of 0-forms and totals of `n`-forms are
kept; for order 2 a nonnegative `n`-form stays nonnegative.

### E.3 Restrictions

Two kinds, both needed:

- **The adjoint** `R = P^T` of the prolongation of the space that the
  residual pairs with. A system `A x = b` in weak form has `x` in a
  space `V` and `b` in the space paired with it (for `d^T * d`: primal
  `k`-forms and dual `(n-k)`-forms); the residual is restricted by the
  transpose of the prolongation of `V`. It commutes with the `d` of the
  residual's complex by transposing `d P = P d`. This is the restriction
  of every linear cycle.
- **The canonical restriction** of cochains: a coarse cell gets the sum
  of the fine cells it is made of (injection on vertices), or the
  overlap-weighted sum where cells are not nested. It satisfies
  `d R = R d` and `R P = 1` on nested grids, keeps totals, and keeps
  nonnegative densities nonnegative. It restricts states: the iterate of
  the nonlinear cycle, the linearization point of coarse Jacobians,
  forms frozen in operators, materials given as forms.

An operator in strong form (`V` to `V`, such as `hodge_laplacian(space)`
with its inverse star on the left) is solved in weak form by multiplying
with the star, which `LinearProblem` can do when the star is diagonal;
otherwise its residual is restricted canonically.

### E.4 The operators

`Prolongation` and `Restriction` are `LinearOperator`s between spaces of
two levels. They meet the capability contract: action and transpose as
kernels, assembly as `MATAIJKOKKOS` (for Galerkin products and for
`PCMG` when asked). Their kernels are written in the stencil
representation, which gains an access across two grids: a statement on
the fine grid reads `coarse((p + offset) / 2)` with weights chosen by
the parity of `p`, and a statement on the coarse grid reads
`fine(2 p + offset)`; wall rows come from the tables. Being linear,
their derivatives are themselves; the transposes are generated in
gather form like those of every stencil.

`Prolongation::create(coarse_space, fine_space, {.order = 2})`,
`Restriction::create(fine_space, coarse_space, {.kind = Adjoint | Canonical, .order = 2})`,
and `transfer(hierarchy, l, multi_space)` for block systems.

## F. Design: coarse operators

**Rediscretization** is the default. A problem that wants multigrid
gives a *level builder*, a function from a level of the hierarchy to its
operator there: the same code that built the fine operator, called with
the level's spaces. Coarse operators are then ordinary operators: matrix
free or assembled, with compiled kernels that are shared between levels
(the program is the same, only the extents differ, so the kernel cache
hits). Operators that hold frozen forms (a Jacobian at an iterate, a
velocity, a material form) get the canonical restriction of those forms
on each level, refreshed when the form changes (`Form::state()`).

**Galerkin** coarse operators `P^T A P` are the option, by `MatPtAP` on
assembled matrices, where rediscretization is not good enough:
coefficients that jump inside coarse cells, cells that are not nested,
an operator given only as a matrix. They cost an assembled matrix per
level and stencils that grow to `3^n` points.

**Galerkin stars.** For an operator built from `d` and stars,
`P^T (d^T * d) P = d^T (P^T * P) d` (C.1): Galerkin coarsening is
rediscretization with the coarse star `P^T * P`. A star option
`HodgeScheme::Coarsened` (a sparse star assembled once from the fine
one) would give Galerkin coarse operators that stay composed, matrix
free and differentiable. It is a later refinement (R.11), listed here
because it is the reason to insist on commuting transfers.

**What to use when.**

| Operator | Coarse operators |
|---|---|
| scalar, smooth coefficients | rediscretized |
| scalar, jumping coefficients | Galerkin (or coarsened stars) |
| curl-curl, mixed and saddle point forms | rediscretized (Galerkin gave the same counts, C.3 to C.5) |
| eliminated Hodge Laplacian | rediscretized; Galerkin only with `P` of order 4 (C.4) |
| high-order stars | the low-order operator on every level (section J) |

**Singular operators.** The null space of each level is built on that
level (constants) or restricted canonically (harmonic forms, user
vectors); smoothers and the coarsest solve work on its complement.

**Shifted operators.** `sigma S + tau J` reads its coefficients when
applied, so one hierarchy serves every time step size.

## G. Design: point, line and auxiliary-space smoothers

**Jacobi and Chebyshev.** The default for scalar problems is PETSc's
`KSPCHEBYSHEV` with `PCJACOBI`, of degree 2, with the largest eigenvalue
estimated by a few Krylov iterations at setup. It needs only the action
and the diagonal, so it is matrix free and runs on devices. Operators
gain a `diagonal()` capability: from the assembled matrix where there is
one, and from a generated kernel otherwise (the fill kernel of the
assembly restricted to the diagonal entries; composed operators through
their statements). The shells implement `MatGetDiagonal` with it.

**Coloured Gauss-Seidel** (red-black on 5- and 7-point operators, more
colours on wider stencils) is a later option; it halves the factor of
Jacobi per sweep but needs the rows, not only the diagonal.

**Line and plane smoothers.** For anisotropy that semi-coarsening cannot
follow (it varies in space, as in a stretched boundary layer), lines
along the strongly coupled axis are solved exactly with the banded
pencil solves of `tensor_solve`, in two colours. Planned as an option
after semi-coarsening, since atmosphere-like grids with one thin axis
are covered by semi-coarsening.

**The Hiptmair smoother** for `A` on `k`-forms whose dominant term has
the kernel `range(d)`: a point sweep on `A`, then a point sweep on the
potential problem `d^T A d` on `(k-1)`-forms, whose correction is added
through `d`. In discrete exterior calculus `d` is exact and free, the
potential operator is a composed operator (for `sigma * + d^T * d` it
is `sigma d^T * d`), and no patch matrix is stored. Measured: 0.37 to 0.38 per
cycle and 9 to 10 Krylov iterations, independent of `sigma`, the size
and the boundary (C.3, C.5). In 3D the potential problem of 2-forms is a
curl-curl problem on 1-forms, which is only smoothed, not solved. This
is also the cheapest answer to the proposal's risk R6 (patches too
expensive) before the auxiliary-space preconditioners of RM6.

## H. Design: patch smoothers

### H.1 Patches

A patch is a set of unknowns that are solved for together. On a cubical
complex the useful sets are stars:

- **The star of a primal vertex**: the vertex and every edge, face and
  cell that touches it: `1 + 2n` edges, and so on, 9 cells in 2D, 27 in
  3D. The patch of a system holds the unknowns of its components on
  these cells: 4 or 6 for 1-forms, 12 for 2-forms in 3D, 8 for a flux
  and a mass in 2D, 20 in 3D, 18 for the electric and magnetic fields.
- **The star of a dual vertex**: a primal cell and its faces, edges and
  vertices, which is the classical Vanka patch of staggered grids.

Which one is right follows from the rule of C.5: for each form with a
`d` in the dominant term, the patch must hold the support of `d` of
every basis cochain one degree down on the complex that hosts the form.
For primal-hosted forms these are primal vertex stars; for dual-hosted
forms they are dual vertex stars. So the kind follows from the grid
mapping and the form types, and `PatchKind::Auto` chooses it; the two
kinds, and patches from a user list of cells, can also be asked for.
With essential conditions the constrained values stay in their patches
(their rows are the identity).

Line patches (all unknowns of a column of cells) for extruded and thin
grids are a later kind.

### H.2 Local matrices

Three sources, in the order they are built:

1. **From the assembled matrix.** The positions of every patch entry in
   the CSR arrays are found once per sparsity pattern; a kernel then
   gathers all patch matrices in one pass (the study's `Patches` class
   does this). Block systems are read from their nest blocks.
2. **One matrix per class.** On a rectilinear grid, for an operator with
   constant coefficients, all patches at the same position relative to
   the walls have the same matrix: at most `3^n` classes per level for
   uniform layouts, a few more for the others. One inverse per class is
   computed and reused, as the proposal foresees for regular meshes.
   Linear models (Maxwell, linear waves, the Hodge Laplacian without
   materials) are of this kind on every level.
3. **Matrix free.** A generated kernel fills the patch matrices directly
   from the statements of the operator (the entries are a subset of
   those the assembly kernel fills), so no global matrix exists.

On mapped grids, with variable materials and for Jacobians, each patch
has its own matrix, refilled when the operator changes (every Newton
step, or less often with `-snes_lag_preconditioner`).

### H.3 Local solves

The matrices are small and dense: inverted once (batched LU on the
device), then applied as batched matrix-vector products. Storage is
`m^2` numbers per patch against `m / (cells per patch share)` unknowns:
36 per vertex for 1-forms in 3D (about the size of the assembled
matrix), 144 for 2-forms, 400 for a flux and a mass. This is why the
classes of H.2 matter, and why the eliminated problems of section K are
attractive on mapped grids. A local Schur complement that uses a
diagonal mass block, and local iterative solves (the multigrid within
multigrid of Wichrowski), are later options for large multiphysics
patches. Unlike in high-order finite elements, the patch size does not
grow with the order of the stars: the order widens stencils, not the
number of unknowns per cell, and the smoother uses the low-order
operator (section J).

### H.4 Sweeps

- **Coloured multiplicative** (the default): patches of one colour are
  solved together, colours in sequence with a fresh residual, in
  reverse order after the coarse correction so that the cycle is
  symmetric. `2^n` colours when the operator couples only cells that
  share an `n`-cell (every low-order operator in weak or mixed form);
  `3^n` when it reaches two cells (an eliminated codifferential, a wide
  star), one more reason to smooth the low-order mixed form. Same-colour
  patches share no unknown, so a sweep gives the same result on any
  number of ranks.
- **Additive**, with the partition weights and a Chebyshev polynomial of
  degree 2 around it, or damping. One residual per sweep instead of one
  per colour; measured at 0.35 against 0.245 (C.3). Without damping it
  does not smooth.

### H.5 The implementation

A PETSc preconditioner type of DecLib++ (`PCRegister`, named
`declib_patch`), so that it can be the smoother of any level
(`-mg_levels_pc_type declib_patch`), with its options under the level
prefix, its transposed application, and a view that reports patch
kind, sizes, classes and colours.

## I. Design: cycles and their place in the solvers

**The cycle is PETSc's `PCMG`.** `LinearSolver` configures it from a
hierarchy: the level operators (shells or assembled), the transfers
(shells or assembled), the level smoothers, the coarsest solve. V, W
and full cycles, the numbers of sweeps and every level solver stay
options (`-pc_mg_cycle_type`, `-mg_levels_ksp_type`,
`-mg_coarse_pc_type`). Around it runs any Krylov method: CG for
symmetric positive definite problems with a symmetric cycle, MINRES or
GMRES otherwise.

**Problems give the levels.** `LinearProblem::set_level_builder()` and
`NonlinearProblem::set_level_builder()` take the function of section F;
`LinearSolverOptions::multigrid` (a `MultigridOptions`: hierarchy,
transfer order, coarse operators, smoother, cycle) turns the
preconditioner on. A preconditioner operator or builder of the problem
(the low-order surrogate of section J) is rediscretized on the levels
instead of the operator itself.

**Block systems.** Two ways, both supported:

- *monolithic*: one hierarchy for the whole multi-form, transfers that
  are block diagonal, a patch smoother across the components. This is
  what the saddle point problems of B.5 use;
- *inside a field split*: `MultigridOptions` per split name, so that a
  Schur factorization can use multigrid on its blocks (the classical
  Helmholtz solve of semi-implicit models, with the exact Schur
  complement that `schur_complement()` builds for a diagonal mass
  block).

**Null spaces and transposes.** The null space of the problem is given
to every level. `solve_transpose` runs the transposed cycle
(`PCApplyTranspose`), which needs the transposes of the level operators,
the transfers and the smoothers, all of which exist by the contract.

## J. High-order stars

In discrete exterior calculus a high-order discretization lives on the
same grid with the same unknowns as the low-order one; only the stars
change. This makes the low-order-refined idea of Dohrmann and of Pazner
and Kolev simpler than in finite elements, as the proposal notes: there
is no refined mesh.

**The default: low-order multigrid as the preconditioner.** The Krylov
method runs on the high-order operator, matrix free; the preconditioner
is one cycle on the same operator built with the low-order star on
every level (the diagonal star on rectilinear and orthogonal grids; the
order 2 Galerkin or metric-averaged star on other maps). Measured: one
or two more iterations than for the low-order problem at orders 4 and 6
(C.6). It keeps patches small, colours few, and assembled matrices
sparse, and it never needs the solve direction of a high-order star
inside a smoother.

**Alternatives**, kept as options: the defect correction
`x -= V_lo(A_ho x)` as a stationary iteration (0.14 and 0.21); and
multigrid on the high-order operators themselves with Chebyshev on
Jacobi, which is fine for scalar problems (0.16, 0.05 with cubic
transfers) when the star is the sparse direction.

**To measure with the library** (R.4): every star scheme and variant
(`Pam`, `Full`, `Sbp`, MGD mass and cross-paired, collocation on both
sides), with walls, on orthogonal and general maps, for problems 1 to 3
and 5; whether the wall closures or strong map distortion degrade the
equivalence; and the same idea for the mass inverses that `TODO.md`
(section 2) wants preconditioned.

## K. Newton's method in GEMINA-DEC's implicit integrators

**What is solved.** For one stage with a Gauss node (the average vector
field method) the step is `x1 = x0 + dt J(xm) g`, `g` the averaged
gradient of the energy. Its Jacobian is `1 - (dt/2) L(xm)` plus terms
from averaging the gradient, with `L` the linearization the model
already provides. For `s` stages the stacked system is
`1 - dt (A (x) L)` with the collocation matrix `A`. Today this solve
has no preconditioner.

**The preconditioner.** A linear multigrid cycle on
`1 - (dt/2) L_lo(xm)` (stage by stage for `s > 1`, see below), where
`L_lo` is a *surrogate linearization* that the model gives per level:

- the low-order stars (section J);
- first-order upwind transport with the weights frozen at the iterate
  in place of WENO and limiters. This is the Picard linearization that
  the models have, at the lowest order; its transport block is an
  M-matrix, which smoothers like, where centred advection defeated the
  patch smoother beyond an advective Courant number of about 5 (C.7);
- dissipation and forcings linearized as the model does.

The Krylov method runs on the true Jacobian, matrix free
(`ExactMatrixFree` or `FiniteDifference`), so the surrogate affects only
the iteration count.

**Two formulations**, both built, chosen per model:

- *Monolithic*: the cycle acts on all variables, with vertex-star
  patches across them. General (advection, thermodynamics, moisture,
  several fluxes). Measured on the linear rotating shallow water
  equations: 6 to 7 iterations for wave Courant numbers from 1 to 64
  (C.5).
- *Eliminated*: where the density-like variables have a diagonal mass
  block and enter the step through their conservation laws, they are
  eliminated exactly (`schur_complement()`), and the flux solves a
  problem of kind B.2 with star patches or the Hiptmair smoother (6 to
  10 iterations). The densities are then recovered from the flux, so
  **every iterate conserves mass to round-off**, and for Maxwell every
  iterate has `dB = 0`; in the monolithic form these hold to the
  tolerance of the solve (C.7). With high-order stars or upwind
  transport the exact Schur complement is not sparse, and the
  eliminated low-order problem becomes the preconditioner of the
  monolithic one, applied as a Schur factorization.

**Several stages.** Either patches that hold the unknowns of all stages
(monolithic multigrid for implicit Runge-Kutta methods, as Abu-Labdeh,
MacLachlan and Farrell do for incompressible flow), with patch sizes
times `s`; or a stage-triangular preconditioner (Rana and co-workers)
whose stage blocks `1 - dt a_ii L` each get the one-stage cycle. The
plan builds the second first: it reuses everything, and patch storage
grows with `s`, not `s^2`.

**Where the work lives.** DecLib++ provides the hierarchy, the level
builders, the patch smoother and the eliminated form. GEMINA-DEC builds
its model on every level from the same YAML block (a mesh override in
its discretization context), provides the surrogate linearization, and
exposes `preconditioner: multigrid` on `energy-conserving` (Newton) and
on the diagonally implicit methods. Its side gets its own plan file in
GEMINA-DEC when step R.9 starts (question S.19).

**Done when** (measured on the double vortex of the thermal shallow
water equations, a 3D Maxwell cavity and an acoustic pulse of
compressible Euler): Krylov iterations per Newton step independent of
the mesh size and of the wave Courant number up to at least 20; time to
solution against `solver: sweeps` at its largest stable step and against
`ssprk3`, reported whichever way it falls.

## L. Nonlinear multigrid

**The cycle.** The full approximation scheme (Brandt): on level `l` solve
`N_l(x) = b_l`; smooth; restrict the iterate canonically and the
residual by the adjoint; solve
`N_{l+1}(y) = N_{l+1}(R x) + R^T (b_l - N_l(x))` approximately by the
same cycle; correct `x += P (y - R x)`; smooth. `N_l` is the residual of
the `NonlinearProblem` rebuilt on level `l` by its level builder, with
the same `sigma` and `tau`, the old state and all frozen forms
restricted canonically, essential values and natural data restricted
through the boundary spaces.

**Smoothers.**

- *Nonlinear patches*: per sweep one linearization of the patch
  matrices (H.2) and per colour one nonlinear residual, which is what
  the study ran;
- *nonlinear Jacobi or Chebyshev* with the diagonal of the Jacobian for
  scalar problems.

The models' own fixed-point sweep is not a smoother: it does not damp
the fast modes once `omega dt > 2`.

**Safeguards.** A line search on the coarse correction, the
`admissible` check of the Anderson iteration applied to every corrected
iterate (so that a state never leaves its domain), and a full multigrid
start (solve on the coarse levels first), the usual cure for the failure
on too coarse a grid seen in C.7 (to be measured in step 10).

**Where it runs.** In `NonlinearSolver`, as its own driver on a
`SNESSHELL` like the Anderson iteration, so that monitors, tolerances
and the convergence test are those of the `SNES`
(`NonlinearSolverOptions::multigrid`). It can be used alone, as the
nonlinear preconditioner of the Anderson iteration, or as a start for
Newton's method.

**What to expect.** FAS needs no global Jacobian and no Krylov vectors,
and its work per cycle is close to that of a linear cycle. It converges
linearly (0.05 to 0.24 per cycle in C.7), so for the `1e-12` of the
energy-conserving methods Newton's method with linear multigrid is the
cheaper solver, and the best use of FAS there is a full multigrid start
followed by one or two Newton steps. Steps with a limiter in the loop
(`step_limiter`) stay with `sweeps`, whose every sweep keeps bounds; FAS
and Newton solve the unlimited equations or those with the limiter
frozen.

## M. The Hodge Laplacian and its eigenvalue problem

**Solves**, by degree:

| Problem | Method |
|---|---|
| `k = 0` and `k = n`, any hosting | scalar multigrid: Chebyshev on Jacobi, semi-coarsening when needed |
| `0 < k < n`, rectilinear, diagonal star, no materials | the eliminated form with point smoothers (it is a scalar Laplacian per component, C.4) |
| `0 < k < n` otherwise | the mixed form on `(s, u)` with vertex-star patches (the star of a vertex holds `s` at the vertex and `u` on the cells that touch it) |
| curl-curl or grad-div with a mass term | star patches or the Hiptmair smoother |
| any of them with high-order stars | the same on the low-order operator, as the preconditioner |

Harmonic forms are passed as the null space, as today. GEMINA-DEC's
Hodge Laplacian model switches from `PCGAMG` to these, with the
algebraic solver kept as an option and as the baseline of the
benchmark.

**Eigenvalues.** Three additions to `EigenSolver`:

1. *Iterative shift-and-invert.* The `ST` solves with `A - sigma B` by
   a Krylov method with the multigrid cycle instead of a factorization.
   For targets at or below the spectrum the shifted operator is
   definite and the cycle is the one above; this also answers the two
   `TODO.md` items on the eigen factorization. For targets inside the
   spectrum the shifted operator is indefinite and multigrid loses its
   robustness as the target rises; the factorization stays the default
   there.
2. *LOBPCG* (Knyazev; SLEPc's `EPSLOBPCG`) for the smallest eigenpairs
   of symmetric pencils, preconditioned by one cycle, with the kernel
   (harmonic forms, and for a curl-curl operator alone the gradients)
   deflated. No inner solves, a block of vectors, matrix free.
3. *Mixed pencils.* The route that inverts by hand on the components
   where `B` is nonzero uses the mixed-form cycle for its inner solves.

`EigenSolverOptions::multigrid` chooses them; `Auto` keeps the direct
solver for small problems. Multigrid eigensolvers in the narrow sense
(the nonlinear cycle applied to the eigenproblem, multilevel
correction schemes) are not planned.

## N. Walls, layouts and mapped grids

**Walls.** Essential conditions: constrained values have identity rows
on every level, the transfers are masked there, and patches keep the
constrained values. Natural data: zero for corrections; the transfers
of dual-hosted forms treat the wall as a node (E.1). Boundary operators
(traces, boundary stars in Robin-like conditions) are built on each
level by the level builder like any other part of the operator.

**Layouts.** `UniformPrimal` and periodic axes nest; `UniformDual` and
the shifted layouts need the general tables and the coarsening rules of
section D. The wall rows of the tables are generated by the same code
for all four.

**Mapped grids.** The transfers act in reference coordinates and do not
see the metric, so they are those of the rectilinear reference grid and
commute with `d` on any map. The metric enters through the level
operators only. Orthogonal maps keep the diagonal star as the low-order
operator. Non-orthogonal maps need a non-diagonal low-order star: the
order 2 Galerkin star (sparse, `3^n` points) or the metric-averaged
star; which smooths better is measured in R.4. Every patch has its own
matrix on a map (H.2). Semi-coarsening follows the mean metric cell
widths of each level; maps whose anisotropy varies strongly in space
are the case for line smoothers.

## O. Stencil language, transposes, parallel runs, devices

- **Stencil language.** The transfers are stencil operators with the new
  access across two grids (E.4). Level operators are the existing
  compiled graphs. The diagonal and the patch matrices come from
  generated fill kernels (G, H.2). No hand-written operator kernels are
  added.
- **Differentiability.** The transfers are linear operators with exact
  transposes. The cycle is not a node of a graph. Adjoint time stepping
  and transposed solves use the transposed cycle, tested against the
  forward one (`<y, B x> = <B^T y, x>` for the cycle `B`).
- **Parallel runs.** Colour sweeps and transfers exchange ghost values
  once per colour or application; their results do not depend on the
  number of ranks, so tests compare iteration counts on 1, 2 and 4
  ranks.
- **Devices.** Vectors, level operators, transfers, Chebyshev, the patch
  gather and the batched local solves are Kokkos kernels. Coarse levels
  with few unknowns waste a device; whether to move them to the host is
  measured in R.11.
- **Kernel compilation.** One program per operator serves all levels.
  The CI kernel cache keeps the suites' cost flat.

## P. Interface

A sketch; names are settled in the steps.

```cpp
auto H = Hierarchy::create(M, {.max_levels = 0, .min_cells = 4, .aspect_ratio = 2});

// Transfers between two levels (section E).
auto P = Prolongation::create(H->space(1, type), H->space(0, type), {.order = 2});
auto R = Restriction::create(H->space(0, type), H->space(1, type), {.kind = RestrictionKind::Canonical});

// A linear problem with rediscretized levels (section F).
auto problem = LinearProblem::create(A, b);
problem->set_level_builder([&](const HierarchyLevel& L) { return build_operator(L.space(type)); });

MultigridOptions mg;
mg.hierarchy = H;
mg.cycle = Cycle::V;
mg.smoother = Smoother::patch({.kind = PatchKind::Auto, .sweep = PatchSweep::Multiplicative});
// or Smoother::chebyshev({.degree = 2}), Smoother::hiptmair()
mg.coarse = CoarseOperator::Rediscretized;

LinearSolver solver(comm, {.ksp_type = KSPFGMRES, .multigrid = mg});
solver.set_problem(problem);
solver.solve(x);
```

`NonlinearProblem::set_level_builder()` takes a builder of the composed
operator; `NonlinearSolverOptions::multigrid` selects the linear cycle
for Newton's method (`MultigridKind::Linear`) or the nonlinear cycle
(`MultigridKind::Nonlinear`). `EigenSolverOptions::multigrid` as in
section M. Python mirrors all of it; level builders are Python
callables.

## Q. Tests, benchmarks and documentation

**Tests.**

- Hierarchy: levels, sizes and decompositions for every layout and
  dimension; geometries and materials of coarse levels against the fine
  ones; conditions carried over.
- Transfers: the identities of C.1 in 1D to 3D, both grid mappings, both
  orientations, every layout, orders 2 and 4, with natural data; the
  contract tests (`check_linear_contract`); accuracy orders on smooth
  forms; positivity for order 2.
- Smoothers: the diagonal against the assembled matrix; patch matrices
  from the three sources agree; a sweep is the same on 1, 2 and 4
  ranks; the transposed sweep.
- Cycles: bounds on the factor or the iteration count for each problem
  of section B on two sizes (so that a regression in robustness fails a
  test), with walls and on maps; the transposed cycle; singular
  problems; the nonlinear cycle against Newton's solution.
- Structure: with the eliminated form, the mass and `dB` after any
  number of iterations to round-off.

**Study and benchmarks.** A study driver in `tools/studies/multigrid/`
repeats section C with the library and fills the gaps of C.9 (3D,
maps, high-order closures, layouts). `benchmarks/multigrid_benchmark.cpp`
measures time to solution and memory against the present solvers and
against `PCGAMG` and hypre (BoomerAMG, AMS and ADS with `d` as the
discrete gradient and curl) on the host, and weak scaling in the number
of cells.

**Documentation.** A user-guide page `multigrid.rst` (hierarchies,
transfers, smoothers, which recipe for which problem, options, examples
in C++ and Python, diagrams of the transfers and of the patches from
`make_figures.py`); a theory page `docs/theory/multigrid.md` (commuting
transfers, why point smoothers fail on kernels, the star rule, the
low-order surrogate, with the measured tables); `solvers.rst` linked
both ways; examples `multigrid_poisson`, `multigrid_maxwell` (3D
curl-curl) and `implicit_shallow_water`; `docs/developer/testing.rst`, `TODO.md` and
the README's solver entry updated as steps land.

## R. Order of work

One pull request per step unless a step says otherwise, each on its own
new branch from `main`, on Chris's go. Each step ends with its tests,
its part of the study and its documentation.

1. **The hierarchy.** `Hierarchy`, coarsened topologies, geometries
   (rectilinear, analytic, polynomial), materials and conditions; all
   layouts; semi-coarsening rules. No solver yet.
2. **The transfers.** Two pull requests: (a) the tables for orders 2
   and 4 on both complexes with walls and every layout, `Prolongation`
   and `Restriction` assembled, the identities; (b) the access across
   two grids in the stencil representation, the matrix-free kernels and
   their transposes, the contract tests.
3. **Scalar multigrid.** `MultigridOptions`, `PCMG` in `LinearSolver`,
   level builders, rediscretized and Galerkin coarse operators, the
   `diagonal()` capability, Chebyshev on Jacobi, the coarsest solve,
   null spaces, transposed solves, multigrid inside a field split.
   Problems B.1 on both complexes, with walls and on maps. The study
   driver and the benchmark start here.
4. **High-order stars.** The low-order surrogate on every level,
   measured for every star scheme with walls and on maps; the mass
   inverses of `TODO.md` section 2.
5. **The Hiptmair smoother.** Problems B.2 in 2D and 3D; the 3D
   curl-curl example.
6. **Patch smoothers.** Three pull requests: (a) patches, colours, the
   gather from assembled matrices, batched local solves, both sweeps,
   the `declib_patch` type, in parallel; (b) one matrix per class on
   rectilinear grids; (c) matrix-free patch matrices from generated
   kernels.
7. **Block systems.** Monolithic cycles on multi-forms, the mixed Hodge
   Laplacian, the saddle point systems of B.5 with walls and in 3D, the
   eliminated form and its conservation tests; the Hodge Laplacian
   recipes of section M.
8. **Eigenvalue problems.** Iterative shift-and-invert, LOBPCG, mixed
   pencils; GEMINA-DEC's eigen runs.
9. **Newton's method in GEMINA-DEC.** Level builders for Jacobians with
   restricted iterates in DecLib++; in GEMINA-DEC (its own plan and
   pull requests) models on every level, the surrogate linearization,
   `preconditioner: multigrid` for the diagonally implicit and the
   energy-conserving methods, several stages; the measurements of
   section K.
10. **Nonlinear multigrid.** The FAS driver, nonlinear patch smoothing,
    the safeguards, the full multigrid start; the GEMINA-DEC option;
    the comparison with step 9.
11. **Conclusions.** Devices and weak scaling measured, coarse levels on
    fewer ranks, coarsened (Galerkin) stars if step 3 or 7 showed the
    need, line smoothers if a case needed them, defaults fixed, "Which
    solver for which problem" in the user guide, `TODO.md` narrowed,
    this file marked finished and kept.

Steps 4, 5 and 6 are independent once step 3 is in; step 8 needs 3 (and
7 for forms between degrees); step 10 needs 6 and 9.

## S. Decisions

Each question has a suggested default after *Default*.

1. **Scope and order.** All eleven steps, in the order of section R?
   *Default: yes.*
2. **The cycle.** PETSc's `PCMG` driven by `LinearSolver`, or a cycle of
   our own? *Default: `PCMG`: options, monitors, transposes and
   composition with field splits come for free.*
3. **Coarse operators.** Rediscretized through a level builder by
   default, Galerkin as an option? *Default: yes.*
4. **Transfers.** Order 2 by default, order 4 as an option, the adjoint
   as the restriction of residuals and the canonical one for states?
   *Default: yes.*
5. **Coarsening.** A factor of 2 only, per axis, with semi-coarsening
   chosen from the cell aspect ratio? *Default: yes; other factors are
   not planned.*
6. **Grids that do not coarsen.** `Hierarchy::create` takes the levels
   that exist and reports them, rather than requiring `2^L m` cells?
   *Default: yes; it throws only when asked for more levels than exist.*
7. **High-order stars.** Low-order multigrid as the default
   preconditioner, multigrid on the high-order operators as an option?
   *Default: yes.*
8. **The patch smoother.** A PETSc preconditioner type of our own,
   rather than a `DMPlex` mirror of the grid to use `PCPATCH`?
   *Default: our own; it runs on devices and reuses matrices by class.*
9. **The default sweep.** Coloured multiplicative, with the additive
   sweep under a Chebyshev polynomial as the option? *Default: yes, on
   hosts and devices; revisited in step 11 with timings.*
10. **Patch matrices.** From assembled matrices first, matrix free
    later (steps 6a and 6c)? *Default: yes.*
11. **The Hodge Laplacian between degrees.** The mixed form with star
    patches as the default route, the eliminated form with point
    smoothers chosen automatically on uniform rectilinear grids with the
    diagonal star and no materials? *Default: yes.*
12. **Implicit steps: which formulation first.** The monolithic saddle
    point system with star patches (general, what the proposal
    describes), then the eliminated form with exact conservation in
    every iterate? *Default: monolithic first, both in step 7.*
13. **Several stages.** The stage-triangular preconditioner first,
    patches over all stages only if it disappoints? *Default: yes.*
14. **The surrogate linearization.** First-order upwind transport with
    frozen weights and low-order stars in the preconditioner, the true
    Jacobian only in the Krylov method? *Default: yes.*
15. **The nonlinear cycle.** Our own driver on a `SNESSHELL` (as the
    Anderson iteration), rather than `SNESFAS`, which wants a `DM`
    hierarchy and gives no hook for admissible states? *Default: our
    own.*
16. **Newton or FAS first.** Newton with linear multigrid (step 9)
    before FAS (step 10)? *Default: yes; C.7 found them equal in cost at
    loose tolerances and Newton ahead at tight ones.*
17. **Eigenvalue problems.** Both iterative shift-and-invert and
    LOBPCG, the factorization staying the default for small problems
    and interior targets? *Default: yes.*
18. **Algebraic baselines.** `PCGAMG` and hypre (with AMS and ADS fed
    by `d`) in the benchmark only, not as library features? *Default:
    benchmark only; exposing AMS and ADS in `LinearSolver` is a small
    separate item if wanted.*
19. **The GEMINA-DEC side.** Its own plan file in GEMINA-DEC, written
    when step 9 starts? *Default: yes.*
20. **The study.** Keep the offline study as it is (2D, rectilinear)
    and measure 3D, maps and high-order closures with the library in
    each step, rather than extend the offline study first? *Default:
    yes.*

## T. Not in this plan

- Octree adaptive meshes, multiblock meshes and their hierarchies (the
  proposal's target, after Parthenon is integrated). The transfers of
  section E are written between two grids related by a factor of 2 so
  that they can serve as the inter-level operators of an adaptive mesh.
- Transfers that also keep bounds or avoid oscillations (the proposal's
  AMR-DEC-4).
- Unstructured (`DMPlex`) grids.
- Algebraic multigrid of our own, and auxiliary-space preconditioners
  (Hiptmair and Xu) beyond the Hiptmair smoother and the hypre baseline.
- Multigrid within patches (local p-multigrid), fast diagonalization of
  patch matrices.
- Multigrid in time, multigrid eigensolvers.
- Bundles with non-trivial connections.

## U. References

From section 3.3 of the proposal:

- W. L. Briggs, V. E. Henson, S. F. McCormick, *A multigrid tutorial*,
  SIAM, 2000.
- K. Tomida, J. M. Stone, The Athena++ adaptive mesh refinement
  framework: multigrid solvers for self-gravity, ApJS 266 (2023).
- M. Wang, Y. Sun, B. Zhu, Matrix-free multigrid with algebraically
  consistent coarsening on adaptive octrees, arXiv:2604.18886 (2026).
- R. S. Sampath, G. Biros, SIAM J. Sci. Comput. 32 (2010); S. Popinet,
  J. Comput. Phys. 302 (2015); J. Teunissen, R. Keppens, Comput. Phys.
  Commun. 245 (2019); J. Teunissen, F. Schiavello, Comput. Phys.
  Commun. 286 (2023); M. Weinzierl, T. Weinzierl, ACM TOMS 44 (2018);
  M. Theillard, C. H. Rycroft, F. Gibou, J. Sci. Comput. 55 (2013):
  multigrid on octree meshes.
- D. N. Arnold, R. S. Falk, R. Winther, Multigrid in H(div) and
  H(curl), Numer. Math. 85 (2000); Preconditioning in H(div) and
  applications, Math. Comp. 66 (1997).
- R. Hiptmair, Multigrid method for Maxwell's equations, SIAM J. Numer.
  Anal. 36 (1998); R. Hiptmair, J. Xu, Nodal auxiliary space
  preconditioning in H(curl) and H(div) spaces, SIAM J. Numer. Anal. 45
  (2007).
- L. F. Pavarino, Additive Schwarz methods for the p-version finite
  element method, Numer. Math. 66 (1993).
- P. E. Farrell, M. G. Knepley, L. Mitchell, F. Wechsung, PCPATCH:
  software for the topological construction of multigrid relaxation
  methods, ACM TOMS 47 (2021).
- P. D. Brubeck, P. E. Farrell, A scalable and robust vertex-star
  relaxation for high-order FEM, arXiv:2107.14758; Multigrid solvers
  for the de Rham complex with optimal complexity in polynomial degree,
  SIAM J. Sci. Comput. 46 (2024).
- M. Wichrowski, arXiv:2510.17785, arXiv:2512.02577, arXiv:2601.13230:
  local p-multigrid solvers for patch smoothers.
- C. R. Dohrmann, SIAM J. Sci. Comput. 43 (2021); W. Pazner, T. Kolev,
  C. R. Dohrmann, SIAM J. Sci. Comput. 45 (2023); W. Pazner, SIAM J.
  Sci. Comput. 42 (2020); W. Pazner, T. Kolev, J.-S. Camier, IJHPCA 37
  (2023): low-order-refined preconditioning.
- G. Tóth, P. Roe, Divergence- and curl-preserving prolongation and
  restriction formulas, J. Comput. Phys. 180 (2002); A. Pletzer, D.
  Fillmore, Conservative interpolation of edge and face data on n
  dimensional structured grids using differential forms, J. Comput.
  Phys. 302 (2015); R. Roy-Chowdhury, T. Shinar, C. Schroeder, J.
  Comput. Phys. 503 (2024); D. S. Balsara and co-workers, Commun. Appl.
  Math. Comput. 5 (2023).
- C. Eldred, Mimetic Galerkin differences, Sandia National Laboratories
  technical report (2022).

Added for this plan (to be checked against the sources when the theory
page is written):

- A. Brandt, Multi-level adaptive solutions to boundary-value problems,
  Math. Comp. 31 (1977): the full approximation scheme.
- U. Trottenberg, C. W. Oosterlee, A. Schüller, *Multigrid*, Academic
  Press, 2001: anisotropy, semi-coarsening, cell-centred transfers.
- S. P. Vanka, Block-implicit multigrid solution of Navier-Stokes
  equations in primitive variables, J. Comput. Phys. 65 (1986).
- S. P. MacLachlan, C. W. Oosterlee, Local Fourier analysis for
  multigrid with overlapping smoothers applied to systems of PDEs,
  Numer. Linear Algebra Appl. 18 (2011); P. E. Farrell, Y. He, S. P.
  MacLachlan, A local Fourier analysis of additive Vanka relaxation for
  the Stokes equations, Numer. Linear Algebra Appl. 28 (2021).
- P. R. Brune, M. G. Knepley, B. F. Smith, X. Tu, Composing scalable
  nonlinear algebraic solvers, SIAM Review 57 (2015).
- R. Abu-Labdeh, S. MacLachlan, P. E. Farrell, Monolithic multigrid for
  implicit Runge-Kutta discretizations of incompressible fluid flow, J.
  Comput. Phys. 478 (2023); M. M. Rana, V. E. Howle, K. Long, A. Meek,
  W. Milestone, A new block preconditioner for implicit Runge-Kutta
  methods for parabolic PDE problems, SIAM J. Sci. Comput. 43 (2021).
- A. V. Knyazev, Toward the optimal preconditioned eigensolver: locally
  optimal block preconditioned conjugate gradient method, SIAM J. Sci.
  Comput. 23 (2001).
- T. V. Kolev, P. S. Vassilevski, Parallel auxiliary space AMG for
  H(curl) problems, J. Comput. Math. 27 (2009).
- D. Cohen, E. Hairer, Linear energy-preserving integrators for Poisson
  systems, BIT Numer. Math. 51 (2011).
