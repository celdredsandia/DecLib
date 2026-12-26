# Coupling blocks while keeping the Hodge-de Rham structure

Study for DecLib, 2026-12-26. Question: which ways of coupling the blocks of a
block-structured grid (conforming first, non-conforming later) keep what a
single block keeps, namely $dd = 0$, discrete integration by parts, and the
Hodge decomposition with a harmonic space of the right dimension.

Scripts and their output are in this folder (NumPy and SciPy only, low-order
diagonal stars, 2D and 3D). Section 7 lists what was measured and what is
taken from the literature. Section 9 adds the checks made for the plan that
followed, `plans/TODO-block-structured-grids.md`.

## 1. Summary

**The structure is decided by which degrees of freedom are identified, and by
nothing else.** Write the uncoupled ("broken") cochains of all blocks as
$C_b^k = \bigoplus_i C_i^k$ with $d_b$ and block stars $\star_b$, and a
coupling as an injective map $E_k$ from the coupled dofs into $C_b^k$. If
$d_b$ maps the range of $E_k$ into the range of $E_{k+1}$, then

$$E_{k+1}\, d_k = d_b\, E_k, \qquad \tilde d = \pm d^T, \qquad \star_k = E_k^T \star_{b,k} E_k$$

give $dd = 0$, an exact integration by parts with boundary terms only on the
true boundary, and a Hodge decomposition for any symmetric positive definite
block stars. The harmonic dimension is then the cohomology of $(C, d)$, which
depends on $E$ only. Accuracy is the business of the stars.

| Coupling | $dd = 0$ | Integration by parts | Harmonic dimension | Notes |
| --- | --- | --- | --- | --- |
| Glue: identify the shared primal cells, sum the dual cells and the stars | exact | exact | exact (cellular cohomology of the union) | Two glued blocks reproduce the single block to rounding. Recommended. |
| Duplicated dofs with a conforming projection, $d_h = d_b P$ (broken FEEC, SBP projection) | exact | exact | exact with a jump stabilization | Equal to gluing when $P$ is the star-orthogonal average; another $P$ keeps the kernel and loses an order. |
| Lagrange multipliers on interface cells (hybridization, FETI-like) | exact | exact | exact | Same solution as gluing. Every degree of the mixed form must be constrained; pairwise constraints are redundant at cross points. |
| Penalty, SAT, numerical fluxes (weak coupling) | per block only | by design | wrong for any finite penalty | The harmonic 1-form of a ring is an eigenvalue $\approx 2N/\tau$ instead of 0. |
| Overset grids with interpolation | no | no | no | Unless cells match in the overlap, which is gluing. |
| 2:1 interface, fine trace = Whitney interpolant of the coarse trace | exact | exact | exact | Second order with the existing block stars. Recommended first step for non-conforming grids. |
| 2:1 interface, coarse trace = sum of the fine trace (fine side free) | exact | exact | exact | First order with the block stars; needs a star for the transition cells. |
| 2:1 interface, direction mixed by degree | exact | exact | wrong (9 instead of 1 in 2D, 31 or 27 in 3D) | Still a complex, with spurious harmonic forms on the interface. |
| 2:1 interface, each field with its own interpolation | no ($\lvert dd \rvert \approx 0.06$ to $0.12$) | exact | lost when the star is not uniform | The usual ghost-cell practice of AMR codes. |

Recommendation: glue, stored as one DMStag per block plus the map $E$ applied
as an interface exchange (copy for primal-hosted forms, sum for dual-hosted
ones), with assembled stars. The same $E$ later carries the 2:1 interpolation
rows, so non-conforming grids are a change of $E$ and not of the operators.

## 2. Setting

A DecLib block is a bounded cubical complex whose primal complex contains its
boundary cells, and whose dual complex has half (quarter, eighth) cells at the
walls, closed by extended dual boundary cells that carry the natural data.
On one block:

- $d$ on the primal complex is the incidence matrix, so $dd = 0$.
- The dual $d$ is $\pm d^T$ plus the contribution of the boundary data, which
  is the discrete integration by parts
  $\langle da, b\rangle = (-1)^{k+1}\langle a, \tilde d b\rangle + \langle \operatorname{tr} a, b|_{\partial}\rangle$.
- With symmetric positive definite stars,
  $C^k = \operatorname{im} d \oplus \star^{-1}\operatorname{im} d^T \oplus \mathcal H^k$
  and $\dim \mathcal H^k = \dim\ker d_k - \operatorname{rank} d_{k-1}$, a Betti
  number of the domain (relative to the essential part of the boundary).

A single DMStag only has nontrivial topology through periodic axes. With
several blocks the layout itself brings it: annuli, plates with holes, O-grids,
the cubed sphere, handles. That is why the harmonic dimension is the property
to watch.

Two transmission conditions hold across an interface between blocks $a$ and
$b$ in the continuum: the traces agree, $\operatorname{tr}_a u = \operatorname{tr}_b u$
(an essential-type condition on the primal side), and the fluxes balance,
$g_a + g_b = 0$ for the natural data on the two sides (a natural-type
condition on the dual side). Every option below is a way of imposing the two.

## 3. Coupling conforming blocks

### 3.1 Gluing

Identify the primal vertices, edges and faces that two or more blocks share
(with a sign where the edge directions disagree), and keep one degree of
freedom for each. $E_k$ is then a signed Boolean matrix with one entry per
row. What this does to the dual complex:

- The dual cell of a shared primal cell is the union of the partial dual cells
  of the blocks around it. A dual-hosted cochain on it is the **sum** of the
  block values ($E^T$), where a primal-hosted cochain is a **copy** ($E$).
- The extended dual boundary cells on an interface disappear: the two sides
  have opposite orientations, so their data cancel in the sum. This is the
  flux balance $g_a + g_b = 0$, imposed by elimination.
- The diagonal star of a shared cell is the sum of the block stars, because
  the dual measures add: $\star = E^T \star_b E$. With material jumps between
  blocks this is the correct average for the continuous (tangential) trace.

All three properties then hold for the reasons they hold on one block: $(C, d)$
is the cellular cochain complex of a regular cell decomposition of the whole
domain. Measured (`run_conforming.py`, 3 cells per block side; Betti numbers
by rank, and the number of zero eigenvalues of each Hodge Laplacian with the
assembled stars):

| Layout | Blocks | Betti, straight forms | Betti, twisted forms |
| --- | --- | --- | --- |
| Rectangle | 2 | 1, 0, 0 | 1, 0, 0 |
| Annulus (3 x 3 minus the centre) | 8 | 1, 1, 0 | 1, 1, 0 |
| Plate with two holes | 13 | 1, 2, 0 | 1, 2, 0 |
| Disk as an O-grid (four valence-3 vertices) | 5 | 1, 0, 0 | 1, 0, 0 |
| Cube surface, the cubed sphere (eight valence-3 vertices, mixed handedness) | 6 | 1, 0, 1 | 1, 0, 1 |
| Torus | 9 | 1, 2, 1 | 1, 2, 1 |
| Moebius band | 3 | 1, 1, 0 | 0, 0, 0 |
| Klein bottle | 9 | 1, 1, 0 | 0, 1, 1 |
| Projective plane | 3 | 1, 0, 0 | 0, 0, 1 |

Every entry agrees with the topology, $dd$ is exactly zero, and the kernel of
each Hodge Laplacian has the Betti dimension. Two blocks glued into a
rectangle give the Hodge Laplacian spectra of the single block of twice the
length to $10^{-13}$.

Three points that matter in practice:

1. **Extraordinary vertices and edges cost nothing topologically.** The dual
   cell of a valence-3 or valence-5 vertex is a triangle or a pentagon made of
   the blocks' quarter cells; the sums above do not care.
2. **Twisted forms need one more sign.** A straight cochain on a shared edge
   changes sign with the edge direction $s = \pm 1$. A twisted cochain also
   changes sign with the determinant of the transition between the two
   blocks' logical frames. In 2D this is $\tau = -s\, o_a o_b$, where
   $o = \operatorname{sign}\det(t, n)$ for the edge direction $t$ and the
   inward normal $n$ in the block's own coordinates. With it, blocks of mixed
   handedness work (the cube surface above), and so do non-orientable layouts,
   where straight and twisted cohomology differ as they should. Without it the
   total of $d$ of a twisted 1-form over the closed cube surface is 5.2 instead
   of 0.
3. **The block layout is an oracle.** Blocks, block faces, block edges and
   block corners form a coarse cell complex with the same cohomology as any
   grid on it. The Betti numbers, also relative to the essential block faces,
   are known before a grid exists. That gives the null-space dimension for
   solvers and a test for every layout. Harmonic representatives should follow
   from coarse cocycles by a commuting prolongation and one projection each
   (not run).

### 3.2 The stars under gluing

The assembled star $E^T \star_b E$ is symmetric positive definite whenever the
block stars are, whatever their kind. What changes with the kind is accuracy
at the interface:

- **Diagonal stars**: the assembled star is the diagonal star of the merged
  cells. On `UniformPrimal` axes with the same spacing on both sides, the grid
  across a regular interface is the uniform grid of one block, and nothing is
  lost. The other layouts put their
  wall cells (the $3h/2$ cells of `UniformDual`, the moved vertices of the
  shifted layouts) at the interface.
- **Galerkin, discrete geometric and metric-averaged stars on mapped blocks**
  are sums over cells already, so they assemble across blocks the same way,
  including at extraordinary vertices and where grid lines kink at a block
  edge (the cubed sphere), which is where a diagonal star stops being
  consistent.
- **High-order stars (Pam, Full, Sbp, collocation, MGD)**: assembling each
  block's star with its wall closure keeps symmetry, positivity and the whole
  structure, with the accuracy of the wall rows at every interface. This is
  the assembly of summation-by-parts operators with shared nodes, and what
  $C^0$ multipatch splines do. Interior accuracy across a regular interface
  needs stencils that reach through it (a halo exchange with index and sign
  transforms). No tensor-product stencil exists around an extraordinary edge,
  so the closure stays there in any case.
- **Cost of the inverse.** Pam and Full keep the wall cells decoupled from
  their neighbours along the wall normal (user guide, not run here). The
  assembled star then does not couple interface cells to block interiors: it
  splits into the block interiors and a lower-dimensional tensor-product star
  on each interface, so its inverse stays a set of independent solves. Stars
  that couple the wall cells to the interior (Galerkin, MGD mass) give one
  global solve.

### 3.3 Duplicated dofs and a conforming projection

Keep every block's cochains, including two copies of each interface cell, and
let a projection $P$ onto the conforming subspace (the range of $E$) do the
coupling: $d_h = d_b P$, $\delta_h = \star_b^{-1} P^T d_b^T \star_b$, block
stars untouched, and a stabilization $\alpha (I - P)^T \star_b (I - P)$ in the
Hodge Laplacian. This is broken FEEC (Campos Pinto and Güçlü), and for a
0-form the projection method of the SBP literature. $d_h d_h = 0$ because
$P d_b P = d_b P$.

Measured on a ring of four blocks (`run_coupling.py`, Betti 1, 1, 0):

- With the star-orthogonal $P = E(E^T\star_b E)^{-1}E^T\star_b$ the spectrum of
  every Hodge Laplacian is the glued spectrum plus $\alpha$ with the
  multiplicity of the duplicated dofs, to $10^{-11}$. The two options are the
  same method.
- With $P$ = "copy from the master side" the kernels are still right, and the
  first nonzero eigenvalue of the 1-form Laplacian has errors 0.30, 0.15, 0.08
  for $N = 4, 8, 16$ against 0.03, 0.008, 0.002 glued: first order instead of
  second. The adjoint operators see only the master's half of the interface
  star. Campos Pinto and Schnack report the same for splines and cure it with
  moment-preserving projections.

So this is not a different discretization but a different way to store and
apply the glued one, and the natural one for DecLib: each block kernel runs
unchanged on its DMStag, and the coupling is an exchange step before
($P$: make copies agree) and after ($E^T$: sum partial dual values) each
operator.

### 3.4 Lagrange multipliers

Keep the blocks separate and impose $J u = \operatorname{tr}_a u - \operatorname{tr}_b u = 0$
with multipliers on the interface cells. The multiplier is the natural data
on the extended dual boundary cells, an object DecLib already has
(`BoundaryFormSpace`, `Trace`, the boundary pairing). For conforming grids
the solution is the glued one. Measured:

- The constraint must be imposed on **every degree of the mixed form**: for
  the 1-form Laplacian, on $u$ and on $\sigma = \delta u$. Constraining $u$
  alone on the eliminated block operator gives nullity 0 on the ring instead
  of 1, because each block then applies its own natural condition
  $\operatorname{tr}\star u = 0$ on the interface.
- With both, the nullity of the saddle matrix is the Betti number (1 for
  $k = 0$ and for $k = 1$ on the ring).
- Pairwise constraints are **redundant at cross points**: on 2 x 2 blocks the
  20 vertex constraints have rank 19, and the saddle matrix has one extra null
  vector (a multiplier, not a solution). In 3D the same count applies to
  edges shared by four blocks (not run). Either pick a spanning set of constraints or solve
  with a method that tolerates the redundancy, as FETI does.

Use: domain-decomposition solvers (FETI-DP, BDDC), and coupling a DecLib block
to something else. The generalized Mayer-Vietoris (Čech-de Rham) sequence over
blocks, interfaces and cross points is the theory behind both the harmonic
dimension and the redundancy; Licht's complexes of distributional forms are
its finite element version.

### 3.5 Penalty and SAT coupling

Add $\tau\,(\text{jump})^2$ terms, or exchange numerical fluxes, in place of
identification. Integration by parts and an energy estimate hold by
construction. The rest does not:

- $dd = 0$ holds block by block only. A curl-free field is the gradient of a
  potential that may jump between blocks.
- The uncoupled complex has Betti numbers 4, 0, 0 on the ring of four blocks.
  With penalties on the jumps of $\sigma$ and $u$, the 1-form Laplacian has
  **no kernel for any finite $\tau$**; the harmonic form shows up as the
  eigenvalue $\approx 2N/\tau$ ($8\cdot10^{-4}$ at $N = 4$, $\tau = 10^4$;
  $3.2\cdot10^{-3}$ at $N = 16$). It reaches zero only in the limit
  $\tau \to \infty$, which is gluing with a stiff operator.
- Shashkin, Goyman and Tretyak report the mirror image for staggered SBP
  shallow water on the cubed sphere: pure SAT coupling leaves a spurious
  stationary mode and an outlier eigenvalue, and averaging the vertex field
  between panels (a projection, option 3.3) removes them; they show
  $\operatorname{curl}\operatorname{grad} = 0$ for the resulting scheme.

Weak coupling still has a place for the upwind part of transport operators.
It should not define $d$.

## 4. Non-conforming interfaces

### 4.1 The rule

One side's trace is slaved to the other's through a transfer operator, and the
coupled space is a subcomplex exactly when **the transfers commute with $d$ on
the interface, with the same direction for every degree**. On a 2:1 interface
the two canonical choices are

- $R$, fine to coarse: the de Rham map, each coarse cell takes the sum over
  its fine cells (injection for vertices);
- $P$, coarse to fine: Whitney interpolation (linear for vertices, an equal
  split for edges and faces), with $RP = I$.

Measured in 2D (`run_nonconforming.py`: coarse $4^2$ and fine $8^2$ blocks,
two interfaces; a strip with walls and a torus) and in 3D (`run_3d.py`:
$3^3$ and $6^3$ blocks, one or two face interfaces, periodic in $z$). "Range"
is the part of $d(\text{coupled space})$ outside the coupled space.

| Interface condition | Range, $\lvert dd\rvert$ | Kernel of $L_k$, 2D strip (1, 1, 0) | 3D solid torus (1, 1, 0, 0) | 3D, random star |
| --- | --- | --- | --- | --- |
| coarse trace = $R$(fine trace), every degree | 0, 0 | 1, 1, 0 | 1, 1, 0, 0 | 1, 1, 0, 0 |
| fine trace = $P$(coarse trace), every degree | 0, 0 | 1, 1, 0 | 1, 1, 0, 0 | 1, 1, 0, 0 |
| vertices by $P$, edges (and faces) by $R$ | 0, 0 | 1, **9**, 0 | 1, **31**, 0, 0 | 1, **31**, 0, 0 |
| vertices and edges by $P$, faces by $R$ | 0, 0 | n/a | 1, 1, **27**, 0 | 1, 1, **27**, 0 |
| linear vertices, parabolic edges (not partners) | 0.06 to 0.12 | 1, 2, 1 on the torus | 1, 1, 0, 0 | 1, **0**, 0, 0 |
| cubic vertices with their parabolic edge partner (torus) | 0, 0 | 1, 2, 1 | not run | not run |

Readings:

- Both one-directional choices are exact in 2D and 3D, with uniform and with
  randomly scaled stars.
- Mixing the direction by degree still gives a complex, but with spurious
  harmonic forms that live on the interface (in 2D, one per coarse interface
  edge). An Euler characteristic count catches it.
- Interpolating each field with its own best formula breaks $dd = 0$ at the
  interface. With a uniform star the harmonic forms survive by accident (they
  are constants, which every interpolation reproduces); with a varying star
  the harmonic 1-form of the solid torus is lost. In 2D the Euler
  characteristic pins the count and hides this, so the test has to be in 3D.
- Higher order is available without losing anything: any interpolatory vertex
  transfer has a unique partner on edges (and faces) that commutes with it,
  for instance cubic vertices with conservative parabolic edges. The MGD basis
  gives such families of any order (not tested here).

AMR codes for MHD have the same two ingredients under other names: the
coarse-fine electric field and flux corrections are the $R$ condition, and the
divergence-preserving prolongations of Balsara and of Tóth and Roe are
commuting $P$ operators for the face field.

### 4.2 Accuracy at a 2:1 interface

With the assembled block stars $E^T \star_b E$ (the diagonal stars of the two
blocks, nothing new), on the strip, for $N = 8, 16, 32, 64$ coarse cells:

| | Conforming $N$ / $N$ | Fine trace = $P$(coarse) | Coarse trace = $R$(fine) |
| --- | --- | --- | --- |
| Poisson, 0-form on primal vertices, $L^2$ rate | 2.00 | 2.00 | 1.06 |
| same, max-norm rate | 2.00 | 2.00 | 1.01 |
| Poisson, 0-form on dual vertices (cell centres), $L^2$ rate | 2.00 | 2.01 | 0.98 |
| same, max-norm rate | 2.00 | 2.00 | 1.01 |
| first eigenvalue of $L_0$, rate | 2.00 | 2.00 | 1.02 |
| first eigenvalue of $L_2$, rate | 2.00 | 2.00 | 0.93 |

- **$P$ (hanging dofs slaved)** is second order under both grid mappings with
  no new star: $P^T \star_{\text{fine}} P$ is a consistent, symmetric,
  non-diagonal interface star that the assembly builds by itself. Its errors
  are a little below those of the conforming coarse grid.
- **$R$ (fine side free)** keeps every fine interface dof, which is the
  finite volume habit (the coarse flux is the sum of the fine fluxes), but
  the block stars are then first order: the coarse block only sees sums, so
  the merged dual cells are not the ones the diagonal star assumes. It needs a
  symmetric star on the transition cells, for which the mimetic finite
  difference and discrete geometric constructions on cells with subdivided
  faces are the candidates. Not built here. Lipnikov, Morel and Shashkov
  report second-order cell values and first-order fluxes for their treatment
  of hanging nodes.

### 4.3 Beyond nested 2:1

- **Other ratios, sliding or unrelated interface grids.** The transfer
  "reconstruct on the sending grid with a commuting basis (Whitney, MGD), then
  apply the de Rham map of the receiving grid" commutes with $d$ by
  construction, for any pair of grids. The alternative keeps the overlay of
  the two interface grids as real cells, which is the $R$ choice and has the
  same star problem plus small cells. Neither was run.
- **Mortar spaces with $L^2$ multipliers** do not give a subcomplex unless
  the multiplier space is built for it. Campos Pinto and Schnack have
  commuting projections for nested 2D spline patches under conditions on the
  layout (four patches per interior vertex).
- **Curved interfaces.** The two sides must share one interface geometry (the
  coarse one, prolonged), or the cells do not match and nothing above applies.

## 5. What this means for DecLib

1. **One mechanism.** Every exact option is a choice of $E$. Conforming
   identification, 2:1 Whitney slaving and general commuting transfers differ
   in the rows of $E$ only. Keeping $E$ explicit (rather than a global
   numbering with shared dofs hard-wired) makes the non-conforming extension a
   data change.
2. **Storage.** One DMStag per block, duplicated interface cells, and two
   exchange operations: *copy* for primal-hosted forms and *sum* for
   dual-hosted ones. A dual-hosted form then has a consistent representation
   (each block holds its block star applied to the common primal value) and an
   additive one (partial sums), as in domain decomposition.
3. **Stars.** Assembled block stars first: exact structure, and the accuracy
   listed in 3.2. Through-interface stencils for the high-order stars are an
   accuracy upgrade that does not touch the structure.
4. **Orientation data per interface**: the index permutation, the edge signs,
   and the transition determinant for twisted forms.
5. **Tests that come for free**: two blocks against one block (equal spectra),
   and the kernel dimensions of every Hodge Laplacian against the Betti
   numbers of the block layout, on an annulus, an O-grid and the cube surface.
6. **Operators beyond $d$ and $\star$.** The primal cup product is local to a
   cell, so it and its Leibniz rule carry over unchanged. Adjoint and Whitney
   cups, the TRiSK operators and the extrusion reconstructions read
   neighbours across interfaces: they need the halo exchange, the general
   polygon form of their weights at extraordinary vertices, and one value per
   shared face so that fluxes stay single valued.

## 6. Open points

- A symmetric high-order star at extraordinary edges and vertices better than
  the wall closure.
- A symmetric second-order star for the $R$ condition (fine side free).
- Commuting transfers from the MGD basis for high-order non-conforming
  interfaces, and transfers for non-nested interface grids.
- Mapped blocks whose grid lines kink at block edges: which of the existing
  non-diagonal stars to use by default there.

## 7. What was checked and what was not

Measured here: everything in the tables of sections 3.1, 4.1 and 4.2, and the
numbers quoted in 3.3 to 3.5. All with second-order diagonal block stars on
flat, uniform blocks; ratios 2:1 only; face interfaces only in 3D (no 3D
layout with a block edge shared by three or five blocks).

Not measured: high-order stars across interfaces, mapped geometries, the
nonlinear operators, overset grids (the row in the summary table is by
reasoning), parallel runs, anything in DecLib itself.

Literature opened for this study:

- M. Campos Pinto, Y. Güçlü, *Broken-FEEC discretizations and Hodge Laplace problems*, [arXiv:2109.02553](https://arxiv.org/abs/2109.02553).
- M. Campos Pinto, F. Schnack, *Bounded commuting projections for multipatch spaces with non-matching interfaces*, [arXiv:2303.14449](https://arxiv.org/pdf/2303.14449).
- M. Campos Pinto, F. Schnack, *Broken-FEEC on multipatch domains with local refinements*, [arXiv:2511.22206](https://arxiv.org/abs/2511.22206v1).
- V. Shashkin, G. Goyman, I. Tretyak, *Summation-by-parts finite-difference method for linear shallow water equations on staggered curvilinear grids in closed domains*, [arXiv:2501.07323](https://arxiv.org/html/2501.07323v1).
- V. Jain, Y. Zhang, J. Fisser, A. Palha, M. Gerritsma, *A conservative hybrid method for Darcy flow*, [arXiv:1904.11909](https://www.arxiv.org/pdf/1904.11909).
- K. Lipnikov, J. Morel, M. Shashkov, *Mimetic finite difference methods for diffusion equations on non-orthogonal non-conformal meshes*, J. Comput. Phys. 199 (2004), [pdf](https://cnls.lanl.gov/~shashkov/papers/JCP-03-LMS.pdf).
- G. Tóth, P. L. Roe, *Divergence- and curl-preserving prolongation and restriction formulas*, J. Comput. Phys. 180 (2002), [pdf](https://public.websites.umich.edu/~gtoth/Papers/Toth2002_amrct.pdf).

Found by search, cited from their abstracts or from memory, not opened:

- M. Licht, *Complexes of discrete distributional differential forms and their homology theory*, [arXiv:1410.6354](https://arxiv.org/pdf/1410.6354).
- G. Awanou, M. Fabien, J. Guzmán, A. Stern, *Hybridization and postprocessing in finite element exterior calculus*, [arXiv:2008.00149](https://arxiv.org/abs/2008.00149).
- J. Hicken, D. Del Rey Fernández, D. Zingg, *Multidimensional summation-by-parts operators: general theory and application to simplex elements*, [arXiv:1505.03125](https://arxiv.org/abs/1505.03125) (assembly of SBP operators with shared nodes).
- A. Buffa, J. Dölz, S. Kurz, S. Schöps, R. Vázquez, F. Wolf, *Multipatch approximation of the de Rham sequence and its traces in isogeometric analysis*, [arXiv:1806.01062](https://arxiv.org/abs/1806.01062v2).
- J. Thuburn, C. Cotter, *A framework for mimetic discretization of the rotating shallow-water equations on arbitrary polygonal grids*, [Exeter repository](https://ore.exeter.ac.uk/repository/handle/10871/9405) (non-diagonal stars for the cubed sphere).
- D. Balsara, *Divergence-free adaptive mesh refinement for magnetohydrodynamics*, J. Comput. Phys. 174 (2001); P. Olsson, *Summation by parts, projections, and stability*, Math. Comp. 64 (1995). From memory.

## 9. Checks made for the plan

Added with `plans/TODO-block-structured-grids.md` (conforming blocks, the
projection approach of section 3.3, a new PETSc DM). The plan states the
results where it uses them; the numbers are in the `results-*.txt` files.

- **Which projection** (`run_projection.py`): two blocks with a 2:1 jump of
  the normal spacing on a torus, eigenvalues of $L_0$, $L_1$, $L_2$ at
  $\pi^2$ with both phases. Weights by each copy's share of the dual cell
  are identical to gluing with diagonal stars and second order with Whitney
  mass stars; the plain average and the copy from one block are first order
  for $k = 1, 2$. A first version of this test looked at one eigenvalue
  only, whose mode had no flux through the interfaces, and showed no
  difference at all.
- **High-order stars at an interface** (`run_ho_interface.py`, DecLib's own
  star matrices through the Python package): one-sided against the periodic
  star of the merged grid on a ring of two 1D blocks. `Full` drops from
  order 4 or 6 to 3 on every layout; `Sbp`, collocation `Mass` and the MGD
  mass stars keep their order one-sided.
- **Cubed sphere** (`run_cubed_sphere.py`): six gnomonic blocks in
  $\mathbb R^3$, metric $J^T J$ from $3 \times 2$ Jacobians, Whitney mass
  stars per block, glued. Betti numbers $(1, 0, 1)$, eigenvalues $l(l+1)$ at
  second order. With the local projection the 2-form Laplacian drops to
  order 1.4.
- **Kinked interfaces** (`run_mapped_interface.py`): the reason for that
  drop. With cross-metric terms in the block star, the two parts of a dual
  cell at an interface do not carry a fixed ratio of the whole where the
  coordinate lines kink: the defect $|(I - P^T) \star_b E x| / |\star_b E x|$
  on the interface edges is 0.40 at every resolution (and $O(h)$ at a smooth
  interface). The exact projection has none.
- **Cost of the exact projection** (`run_projection_solve.py`): the
  assembled star preconditioned by block-local inverse stars and the local
  average has condition number 1.24 to 1.35 on the cubed sphere.
- **Ghost exchange on PETSc** (`blockstag_exchange.py`, petsc4py, PETSc
  3.26.2): one `DMStag` per block, connectivity from corner ids with random
  block frames, one scatter per block with index transforms and orientation
  signs. $d$ commutes with the exchange in the first ghost layer for 0- and
  1-forms on four layouts and 1, 2 and 4 ranks; four wrong rules fail.
  Needs mpi4py; run with `mpiexec -n 4 python blockstag_exchange.py`.
- **One-sided high-order stars with a local projection**
  (`run_ho_local_projection.py`, DecLib's matrices, 1D): block-local inverse
  stars plus the average of the copies equal the inverse of the assembled
  star to round-off for `Pam`, `Full`, `Sbp` and collocation `Mass` (their
  wall rows are decoupled along the normal); for the MGD mass stars they
  differ by a few percent and the eigenvalues drop to third order.
- **A discrete geometric star for a local projection**
  (`run_decoupled_star.py`): in the cells next to a glued face the cell
  point is moved onto the normal of the interface edge, and the cell matrix
  that is exact for uniform fields and diagonal in the row of that edge is
  taken. The local projection is then the exact one, also at a kinked
  interface, and the star stays second order on two mapped blocks. On the
  cubed sphere the 24 cells at block corners cannot decouple both of their
  interface edges (the normals meet at the opposite corner); with one edge
  decoupled there the local projection gives rates of 1.8 to 1.9, close to
  the exact one. The plan's section F.5 lists what the study still has to
  settle.
- **The block layout as a complex**: `run_conforming.py 1` (one cell per
  block) gives the same Betti numbers as finer grids on all nine layouts.

## 8. Files

| File | Content |
| --- | --- |
| `complexes.py` | Tensor-product block complexes, traces, 2:1 transfers, the map $E$, Betti numbers, Hodge Laplacians |
| `test_builder.py` | $dd = 0$ and Betti numbers of single blocks; traces and transfers commute with $d$; $RP = I$ |
| `run_conforming.py` | Section 3.1: nine layouts, straight and twisted forms, two blocks against one |
| `run_coupling.py` | Sections 3.3 to 3.5: glued, uncoupled, penalty, projection, multipliers on a ring; cross point |
| `run_nonconforming.py` | Sections 4.1 and 4.2 in 2D |
| `run_3d.py` | Section 4.1 in 3D |
| `run_projection.py` | Section 9: projections on two blocks of different spacing |
| `run_ho_interface.py` | Section 9: one-sided and across-the-interface high-order stars (needs DecLib's Python package) |
| `run_cubed_sphere.py` | Section 9: the cubed sphere in $\mathbb R^3$ |
| `run_mapped_interface.py`, `run_projection_solve.py` | Section 9: kinked interfaces, cost of the exact projection |
| `run_ho_local_projection.py` | Section 9: one-sided high-order stars with a local projection (needs DecLib's Python package) |
| `run_decoupled_star.py` | Section 9: a discrete geometric star with decoupled interface rows |
| `blockstag_exchange.py` | Section 9: ghost exchange between `DMStag` blocks (needs petsc4py and mpi4py) |
| `results-*.txt` | Output of each script |
