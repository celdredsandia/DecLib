# Plan: block-structured grids (conforming blocks, projection coupling, `DMBlockStag`)

This file is a plan, not documentation. It says how DecLib++ goes from one
structured block to a grid made of several conforming structured blocks:
what exists, the coupling (the projection approach), the new PETSc DM
(`DMBlockStag`, built on `DMStag`), the DecLib backend on top of it, mapped
blocks and manifolds whose geometric dimension exceeds the topological one
(the cubed sphere), the Hodge stars at block interfaces (one-sided and
across the interface), the nonlinear operators, the solvers, how it is
tested and documented, the order of work, and the questions for Chris
(section M, each with a default). The file stays in `plans/` as a record
when the work is done.

Scope, as requested (Chris, 2026-12-26): "build a plan, just for the
conforming block case for now, using the projection approach. It should
include a new petsc DM, "DMBlockStag" that is based on DMStag. We want to
be able to handle blocks with boundaries, mapped blocks, nonlinear
operators and high-order Hodge stars. For the stars, consider both 1-sided
and across interface options. We should also add support here for
topological dimension that differs from geometric dimension, to support
manifolds such as the cubed sphere."

**Status: proposed.** Nothing is decided. The steps of section L start
after Chris has answered section M, run one at a time on his go, one pull
request per step (some steps are split), and start after the last step of
the stencil language plan has landed, so that every operator already runs
its own lowered statements.

**Requirement for every step** (Chris's standing rule): every new operator
and option is written in the stencil language, or lowered to it, and is
fully differentiable in all its inputs. A step that cannot meet this for
some case says which one and why, and adds it to `TODO.md`.

**How the request is read** (each reading is a question in section M):

- *Conforming blocks*: each block is a tensor-product grid (one `DMStag`);
  two blocks meet along a whole face, with the same cells on both sides
  (the same number of cells, coinciding cell by cell). Any number of blocks
  may meet at a block vertex in 2D or along a block edge in 3D, so O-grids
  and the cubed sphere are in. Hanging nodes, 2:1 interfaces and overset
  grids are not (section N).
- *The projection approach*: the cells on a block interface are stored
  once per block (duplicated interface degrees of freedom, per-block
  vectors), block operators are the single-block operators unchanged, and
  the blocks are coupled by conforming projections applied between them
  (section B). With the exact projection the coupled operators are the
  operators of the glued grid, so $dd = 0$, integration by parts and the
  Hodge decomposition with the right harmonic space hold as on one block.
- *Blocks with boundaries*: a block face that no other block shares is a
  wall, with everything walls have today: the layouts, natural data on the
  extended dual boundary, essential conditions, boundary operators.
- *Topological dimension that differs from geometric dimension*: a grid of
  topological dimension $n$ whose blocks are mapped into $\mathbb R^m$
  with $m > n$ (a surface in space, a curve in the plane or in space). It
  is added for one block as well as for many.

**Checked statements.** The statements marked "checked" or "measured" come
from prototypes written for this plan and for the study that preceded it
(Chris's question of 2026-12-26 on coupling options). Scripts and output
are in `tools/studies/block-structured-grids/` (a copy is in the project
files folder, `block-coupling-study/`); its `FINDINGS.md` is the study,
and its section 9 lists the checks made for this plan:

- `run_conforming.py`, `run_coupling.py`: gluing and the projection
  approach on nine block layouts (NumPy, diagonal stars); the Betti numbers
  and the sign rule for twisted forms.
- `run_projection.py`: which projections keep second order on two blocks
  of different spacing, with diagonal and with Whitney mass block stars.
- `run_ho_interface.py`: one-sided against across-the-interface stars with
  DecLib's own star matrices (every layout, `Pam`, `Full`, `Sbp`, MGD,
  collocation), assembled through the Python package.
- `run_cubed_sphere.py`: the cubed sphere as six blocks mapped into
  $\mathbb R^3$, metric from the $3 \times 2$ Jacobian.
- `run_mapped_interface.py`, `run_projection_solve.py`: mapped blocks whose
  coordinate lines kink at the interface; the cost of the exact projection.
- `blockstag_exchange.py`: the ghost exchange between blocks on PETSc
  3.26.2 through petsc4py (one `DMStag` per block, connectivity from corner
  ids, index transforms and orientation signs), on 1, 2 and 4 ranks.
- `run_ho_local_projection.py`, `run_decoupled_star.py` (added on Chris's
  questions of 2026-12-26, section F.5): the one-sided high-order stars
  with a local projection, and a first discrete geometric star built for
  one.

Everything else in this plan is design that has not been run.

## Contents

- A. What exists
- B. The projection approach
- C. `DMBlockStag`
- D. The DecLib backend
- E. Geometry: mapped blocks and embedded manifolds
- F. Hodge stars at interfaces
- G. Operators
- H. Differentiability and the stencil language
- I. Solvers and the harmonic space
- J. Output
- K. Tests, documentation, measurements
- L. Order of work
- M. Questions for Chris
- N. Not in this plan
- O. References

---

## A. What exists

### A.1 DecLib on one block

- `stag::Topology<Dim>` owns one `DMStag` (dimension 1 to 3). Form spaces
  get their vectors from `create_compatible_dm(k, dof)`. Non-periodic axes
  are always `DM_BOUNDARY_GHOSTED`.
- The primal complex contains its boundary cells. The dual complex is
  closed at walls by the extended dual boundary: the dual cells cut by a
  wall are part cells (half cells on `UniformPrimal`), and the boundary
  dual cells hold natural data, stored in the ghost layer of the local
  vector. A form can also hold exterior values on the ghost layers
  (`Form::set_exterior_values`), which the extrusion interior product reads
  as inflow data. Natural data, exterior values and essential data are
  differentiable inputs.
- The layout of a non-periodic axis (`AxisLayout`: `UniformPrimal`,
  `UniformDual`, `ShiftedDual`, `ShiftedBoth`) is one choice per axis, the
  same at both walls.
- Geometries: `RectilinearGeometry`, and mapped geometries
  (`AnalyticGeometry`, `PolynomialGeometry` of degree 1 to 5).
  `MappedGeometry` documents maps into $\mathbb R^m$ with $m \times n$
  Jacobians and measures $\sqrt{\det(J_A^T J_A)}$, but only $m = n$ is
  implemented.
- Hodge stars: `Diagonal`, `Galerkin` (Whitney, and the MGD basis at
  orders 4 and 6, `Mass` and `CrossPaired`), `DiscreteGeometric`,
  `MetricAveraged`, `HighOrder` (`Pam`, `Full`, `Sbp`), `Collocation`
  (`Mass`, `CrossPaired`). All are symmetric (Chris's rule). At walls,
  `Pam` and `Full` truncate symmetrically on the uniform layouts and use
  closure blocks on the shifted ones; in both cases the wall vertex cell
  stays decoupled along the wall normal.
- Operators run their own lowered statements as generated kernels over one
  block: a kernel gets the ghosted local arrays of its fields, boxes of
  owned cells, and one-dimensional tables per axis (`src/ir/kernel_abi.hpp`,
  version 9).

### A.2 PETSc

- `DMStag` is one logically rectangular block of dimension 1 to 3.
  PETSc's `main` has no block-structured staggered DM (checked 2026-12-26:
  `src/dm/impls` holds composite, da, forest, moab, network, patch, plex,
  product, redundant, shell, sliced, stag, swarm).
- Relatives: `DMComposite` packs DMs into one vector without coupling them;
  `DMForest` (p4est) has a connectivity of trees given by corner ids, with
  face orientations, and is the model for section C.2; `DMPlex` handles
  orientation of shared points with `PetscSectionSym`; `DMNetwork` couples
  subnetworks at shared vertices.
- `DMStag` refuses a rank whose part of the block is narrower than the
  stencil width (met in the prototype: a 3-cell block on 4 ranks with
  width 2). Section C.5 follows from this.
- The extruded grids plan (`plans/TODO-extruded-grids.md`, pull request
  #230) adds another DM built on `DMStag`, with its sources vendored in
  DecLib and registered with `DMRegister`. This plan uses the same route
  (section C.9), and both plans want one internal layout description
  shared by all structured backends (section D.4).

### A.3 The study

`tools/studies/block-structured-grids/FINDINGS.md`, in short. Let $E_k$
map coupled $k$-cochains to per-block ("broken") $k$-cochains, copying a
shared cell's value to each block that holds it, with the sign of the
relative orientation. If the block $d_b$ maps the range of $E_k$ into the
range of $E_{k+1}$, then $E\,d = d_b\,E$ defines a coupled $d$, the dual
$d$ is $\pm d^T$, and with $\star = E^T \star_b E$ all three properties
hold; the harmonic dimension depends on $E$ alone. Measured: gluing
reproduces the Betti numbers on nine layouts (annulus, two holes, O-grid,
cube surface, torus, Moebius band, Klein bottle, projective plane); two
glued blocks equal one block to $10^{-13}$; twisted forms need the
transition determinant; penalty coupling has no kernel for the harmonic
form at any finite penalty; Lagrange multipliers must constrain every
degree and are redundant at cross points; the projection approach equals
gluing exactly when the projection is the star-orthogonal one, and
"copy from one side" is first order.

---

## B. The projection approach

### B.1 Spaces and maps

- $V_k$: the coupled (conforming) $k$-cochains, one value per cell of the
  glued grid. $W_k = \bigoplus_b W_k^b$: the broken cochains, one value per
  cell of each block, so a cell on an interface has one copy per block
  that holds it (two on a face, more at block edges and vertices).
- $E_k : V_k \to W_k$: the copy, with signs (B.5). $E$ is injective and
  $d_b E_k = E_{k+1} d$.
- $Q_k : W_k \to V_k$ with $Q_k E_k = I$: a weighted average of the
  copies. $P_k = E_k Q_k$ is a projection of $W_k$ onto the conforming
  subspace $\operatorname{range}(E_k)$.
- Dual-hosted forms live on the transposed side. A dual cell around an
  interface cell is cut by the interface into one part per block; a broken
  dual cochain holds the parts. $E^T$ sums the parts (assembly), $Q^T$
  splits a whole value into parts by the weights, and $P^T = Q^T E^T$ is
  "sum, then split".

Storage is always broken: per-block vectors. Operators are the block
operators, composed with $P$ and $P^T$.

### B.2 The coupled operators

On the broken spaces, with block operators $d_b$ and $\star_b$:

$$
d_h = d_b P, \qquad
\tilde d_h = \pm P^T d_b^T \ \text{(dual-hosted forms)}, \qquad
\delta_h = \pm \star_b^{-1} P^T d_b^T \star_b ,
$$

and where a problem is solved on the broken space the stabilization
$\alpha\,(I - P)^T \star_b (I - P)$ is added (B.6, I.1).

- $d_h d_h = d_b P d_b P = d_b d_b P = 0$, because $d_b$ keeps the
  conforming subspace. On conforming data $d_h = d_b$: the primal $d$
  needs no exchange at all.
- $\tilde d_h$ is the transpose of $d_h$ for every choice of the weights,
  so the discrete integration by parts is exact for every $P$. On glued
  dual values the dual $d$ does not depend on the weights at all:
  $E^T d_b^T Q^T = (Q d_b E)^T = d^T$. The natural data that each block
  would need on the interface cancel in the sum.
- With the star-orthogonal projection, $Q = \star_g^{-1} E^T \star_b$
  where $\star_g = E^T \star_b E$ is the assembled star, the coupled
  operators restricted to conforming data are exactly the operators of the
  glued grid: $Q \star_b^{-1} Q^T = \star_g^{-1}$. Then the Hodge
  decomposition is that of the glued grid and the harmonic space has the
  dimension of its cohomology (measured in the study: spectrum of the
  projected operator equals the glued spectrum plus $\alpha$ to
  $10^{-11}$).

### B.3 Which projection

The weights only matter where a dual-hosted value is turned back into a
primal-hosted one: in $\star^{-1}$, hence in $\delta_h$.

**Local projection (weights by share).** Each copy's weight is its
share of the whole dual cell: for a diagonal star
$q_i = w_i / \sum_j w_j$ with $w_i$ the block's star entry (part dual
measure over primal measure). This is one exchange with the face
neighbours.

**Exact (star-orthogonal) projection.** $Q = \star_g^{-1} E^T \star_b$.
It is local, and equal to the share weights, exactly when the block star
couples an interface cell only to interface cells and the two blocks agree
on that coupling up to their shares (the parts of a dual cell then carry a
fixed ratio of the whole for every field). That holds for the diagonal
star, for `Pam` and `Full` (the decoupled wall vertex cell) and for `Sbp`
and the collocation `Mass` star on rectilinear blocks (the diagonal norm):
measured in 1D on every layout, where the local and the exact inverse
star agree to round-off (F.5); in 2D and 3D it follows from the
tensor-product structure and is not run. Otherwise the exact projection
is a solve with the assembled star $\star_g$.

Measured (`run_projection.py`, two blocks with a 2:1 jump of the normal
spacing; `run_cubed_sphere.py`; `run_mapped_interface.py`):

| Block stars | Projection | Result |
| --- | --- | --- |
| diagonal | share weights | identical to gluing; second order |
| diagonal | plain average of the copies | first order (rates 0.6 to 0.8) for $k = 1, 2$ |
| diagonal | copy from one block | first order |
| Whitney mass, straight blocks | share weights | second order (errors within 8% of gluing at $N = 32$) |
| Whitney mass, straight blocks | plain average, copy | first order |
| Whitney mass, mapped, smooth interface | share weights | second order; consistency defect $O(h)$ |
| Whitney mass, mapped, kinked interface | share weights | consistency defect 0.40, not decreasing (the three eigenvalues tested on the flat domain still converge at second order) |
| Whitney mass, cubed sphere | share weights | 2-form Laplacian drops to order 1.4 |
| any | exact | equals gluing: second order on all of the above |
| one-sided `Pam`, `Full`, `Sbp`, collocation `Mass` (1D, DecLib matrices) | share weights | identical to exact |
| one-sided MGD mass, orders 4 and 6 (1D, DecLib matrices) | share weights | third order instead of the star's order |
| discrete geometric family with decoupled interface rows (F.5) | share weights | identical to exact, also at a kinked interface |

So a plain average is never right when the two sides differ, the share
weights are right for stars without cross-metric coupling at the
interface, and where the coordinate lines kink across an interface (the
cubed sphere, section E.3) a star with cross-metric terms needs the exact
projection: the two parts of a dual cell do not carry a fixed ratio of the
whole there.

**Cost of the exact projection.** One solve with $\star_g$, for which
the local method is the preconditioner: conjugate gradients on
$E^T \star_b E$ preconditioned by $Q_{loc} \star_b^{-1} Q_{loc}^T$
(block-local inverse stars, which keep their exact tensor-product solves,
then the local average). Measured on the cubed sphere with Whitney stars
(`run_projection_solve.py`): condition number 1.24 to 1.35 for
$N = 4, 8, 16$ (Jacobi on the assembled star: 9.0 and 4.1), so about ten
iterations reach $10^{-12}$, each one block solve per block.

**Design.** The projection is a property of the Hodge star options, with
`Exact` as the default: local where the structure allows it (decided when
the star is built, from the scheme, the geometry and the interface flag of
E.2), the preconditioned solve otherwise. `Local` is an option that skips
the solve, documented with the table above (question M.2).

### B.4 Three exchanges

Every coupled operator is a block operator plus at most three kinds of
exchange between blocks, all linear, all with exact transposes:

| Exchange | What it does | Used by |
| --- | --- | --- |
| halo | fills a block's ghost layers beyond an interface from the neighbour's cells, with index transform and signs | every stencil that reaches across the interface |
| average ($P$) | replaces the copies of an interface cell by their weighted average | primal-hosted results of non-conforming operations |
| sum and split ($P^T$) | sums the parts of an interface dual cell, then splits by the weights | dual-hosted results ($\tilde d$, stars with the sparse side on the primal complex) |

Invariants kept by every operator: primal-hosted forms are conforming
(their copies agree), dual-hosted forms are split by the weights (in the
range of $P^T$). Operators whose block results already satisfy the
invariant skip the exchange: $d$ on primal-hosted forms, the primal cup
product, pointwise algebra, the diagonal star and its inverse.

The halo exchange is the block version of global-to-local; "sum" is the
block version of local-to-global with addition. Both are provided by
`DMBlockStag` (section C.4).

### B.5 Orientation and signs

Two blocks need not agree on the direction of a shared cell, nor on
handedness (the cube surface with its natural frames has both). The sign
of a copy is fixed by the kind of orientation the stored value refers to:

- *inner* (straight forms on primal cells, twisted forms on dual cells):
  the relative orientation of the shared cell in the two block frames;
- *outer* (twisted forms on primal cells, straight forms on dual cells):
  the inner sign times the determinant of the transition between the two
  block frames. In 2D, $\tau = -s\,o_a o_b$ with $s$ the edge sign and
  $o$ the sign of $\det(t, n_{in})$ of each block side.

Checked: with the outer rule the twisted cohomology is right on the
non-orientable layouts (Moebius band $(0,0,0)$, Klein bottle $(0,1,1)$,
projective plane $(0,0,1)$), and on the cube surface the total of
$d\alpha$ over all faces is zero, against 5.2 with the inner rule misused.
The halo signs for all strata, including straight 2-forms across blocks of
opposite handedness, are checked in `blockstag_exchange.py`.

So orientation is never global: straight and twisted forms differ by the
sign rule of their stratum, and non-orientable layouts cost nothing.

### B.6 The harmonic space

- The block layout itself is a cell complex (one cell per block, block
  faces, block edges, block vertices), and it has the Betti numbers of the
  grid (checked: one cell per block against three, all nine layouts,
  straight and twisted). `BlockTopology` computes them once from the
  layout, with walls (absolute cohomology on the primal complex, relative
  on the dual). They size the null spaces of the Hodge Laplacians (I.3)
  and are the oracle of the tests.
- A basis of harmonic forms: Whitney-interpolate a cocycle of the layout
  complex to the grid (closed, because interpolation commutes with $d$),
  remove its exact part with one Poisson solve. One operator,
  `harmonic_forms(space)`.
- On the broken space the coupled operators also vanish on
  $\operatorname{range}(I - P)$. Explicit time stepping never leaves the
  conforming subspace. Solves either add the stabilization
  $\alpha (I - P)^T \star_b (I - P)$ or work in the conforming numbering
  (I.1).

### B.7 Blocks with boundaries

A block face without a neighbour is a wall and is treated exactly as
today. Where a wall meets an interface:

- the interface cells lying on the wall are boundary cells of both blocks;
  an essential condition constrains all copies (the constrained set is
  closed under $E$, checked when the conditions are set);
- the boundary dual cells at such a cell are parts as well, so natural
  data are summed and split like every dual-hosted value;
- wall layouts and closures along the wall are those of each block, and
  the two blocks must use the same layout along a shared wall direction
  (checked when the grid is built).

---

## C. `DMBlockStag`

### C.1 Approach

A new DM type (working names: type `DMBLOCKSTAG` = `"blockstag"`,
functions `DMBlockStag...`) that owns one `DMStag` per block and the
connectivity of the blocks, and provides the vectors, exchanges and maps of
section B. `DMStag` itself is not changed.

| Alternative | Why not |
| --- | --- |
| `DMComposite` of `DMStag`s plus DecLib code for the coupling | the coupling (orientation, exchange, signs) is the hard part and is reusable outside DecLib; a DM gets `DMGlobalToLocal`, coordinates, viewers and options for free |
| `DMForest`/p4est with one tree per block, uniform refinement | the cells of a tree are in Morton order without the `DMStag` layout that every DecLib kernel relies on; no staggered strata |
| `DMPlex` of the whole grid | gives up structured kernels, the reason for `DMStag` |
| growing `DMStag` to hold several blocks | changes a mature DM for all its users |

### C.2 Describing a block grid

As in p4est: a list of block corners, and per block its $2^n$ corner ids
in the block's own frame, the number of cells per axis, and the boundary
type per face (periodic within the block, wall, or shared, the last found
from the corner ids).

- Two block faces with the same corner ids are glued; the order of the
  ids gives the orientation (which axis meets which, and reversals). In 3D
  a face has eight possible orientations.
- Checks at setup: a face is shared by at most two blocks; the cell
  counts agree along every glued face (so they are constant along "sheets"
  of blocks); a block is not glued to itself other than by `DMStag`
  periodicity (question M.18).
- Classification at setup: each block vertex (2D) and block edge and
  vertex (3D) is *regular* (4 blocks around an interior vertex in 2D, 4
  around an edge and 8 around a vertex in 3D, or the wall equivalents) or
  *extraordinary* (anything else: 3 at the corners of the cubed sphere and
  of an O-grid, 5 or more elsewhere).
- Helpers: a brick of blocks, an annulus, an O-grid, the cube surface
  (cubed sphere), later creation from a coarse `DMPlex` of quadrilaterals
  or hexahedra.

Checked (`blockstag_exchange.py`): connectivity from corner ids, with
every block given a random one of the eight frames, on a $3 \times 3$
arrangement with different cell counts per row and column, the cube
surface, a Moebius band and an O-grid.

### C.3 Interface (working names)

```c
DMBlockStagCreate(comm, dim, nblocks, ncorners, corners[], cells[], boundary[], dof0, dof1, dof2, dof3, stencilType, stencilWidth, &dm);
DMBlockStagGetNumBlocks(dm, &nb);
DMBlockStagGetBlockDM(dm, b, &stag);                 /* the block's DMStag */
DMBlockStagGetNeighbor(dm, b, face, &nb, &nface, &orientation);
DMBlockStagGetCornerType(dm, b, corner, &type);      /* regular, extraordinary, wall */
DMBlockStagSetStratumSign(dm, stratum, rule);        /* none, inner, outer (B.5) */
DMBlockStagCreateCompatibleDMBlockStag(dm, dof0, dof1, dof2, dof3, &dm2);
DMBlockStagGetBlockVec / RestoreBlockVec(dm, X, b, &Xb);            /* a block's part of a global vector */
DMBlockStagGetBlockLocalVec / RestoreBlockLocalVec(dm, L, b, &Lb);
DMBlockStagAverage(dm, weights, X);                  /* P  */
DMBlockStagSumSplit(dm, weights, X);                 /* P^T */
DMBlockStagGetConformingMap(dm, &sf, &signs);        /* broken dof -> coupled dof: the map E */
DMBlockStagCreateConformingVec(dm, &xc);  DMBlockStagBrokenToConforming / ConformingToBroken(...);
```

plus the standard DM operations: `DMCreateGlobalVector`,
`DMCreateLocalVector`, `DMGlobalToLocal`, `DMLocalToGlobal` (insert and
add), `DMCreateMatrix`, coordinates, `DMView`, `DMSetFromOptions`.

### C.4 Vectors, numbering, exchanges

- *Global vector*: the block global vectors one after the other (on each
  rank, its part of block 0, then of block 1, and so on). Interface
  degrees of freedom are duplicated. This is the broken space $W$.
- *Local vector*: the block local vectors one after the other, each with
  its ghost layers.
- `DMGlobalToLocal`: `DMStag`'s exchange inside each block, then the
  ghost layers beyond every glued face from the neighbour block, with the
  index transform of the face orientation and the sign rule of each
  stratum (one `PetscSF` for the whole DM, signs applied on the leaves).
  Ghost cells at regular block edges and vertices are filled by composing
  face transforms; at extraordinary ones they are marked invalid (C.6).
- `DMLocalToGlobal` with `ADD_VALUES` is the exact transpose (ghost
  contributions go back to the neighbour's cells, with signs).
- $P$ and $P^T$: one `PetscSF` over the copies of interface cells with a
  weight vector (ones for a plain sum).
- *Conforming numbering*: the map $E$ as a `PetscSF` with signs and as a
  `Mat` (one $\pm 1$ per row), for solvers that want the coupled unknowns
  (I.1).

Checked (`blockstag_exchange.py`, 48 runs: four layouts, four random
choices of block frames, 1, 2 and 4 ranks): with the exchanged ghost
layers, $d$ taken with a block's own stencil in the first layer beyond a
glued face equals the neighbour's $d$, for 0-forms and for 1-forms
(straight 2-forms across blocks of opposite handedness included), and
exchanged edge values match the geometry from exchanged coordinates;
defects below $10^{-15}$. Each of four deliberately wrong rules (normal
sign, tangential sign, reversal of the tangential index, handedness
factor) fails the same checks with defects of order one. The prototype
looks up the neighbour's global indices through a table gathered from all
ranks; the DM computes them from the blocks' ownership ranges instead. It
is 2D; the 3D face transforms are part of step 1.

### C.5 Parallel layout

`DMStag` needs every rank's part of a block to be at least as wide as the
stencil, so spreading every block over all ranks fails for small blocks
and wastes exchanges for many blocks. Design:

- each block lives on a contiguous range of ranks, sized by its share of
  the cells (a sub-communicator per block; several blocks may share a
  rank, a rank may hold none of a block);
- the option `-dm_blockstag_layout` chooses between this (`balanced`, the
  default), every block on all ranks (`spread`, the prototype's layout)
  and a user-given assignment.

Not checked: blocks on sub-communicators. Step 1 prototypes it first.

### C.6 Block edges and vertices

- Regular: corner and edge ghost cells exist and are filled, so every
  single-block stencil works unchanged.
- Extraordinary: there is no logically rectangular neighbourhood. Face
  ghost layers are still filled; the diagonal ghost cells are marked
  invalid, and the DM reports the mask. Section G.4 says what each
  operator does there.

### C.7 Coordinates

- The coordinate DM is a `DMBlockStag` with vertex degrees of freedom,
  one per coordinate component, exchanged like any 0-form with several
  components (checked in the prototype, coordinates in $\mathbb R^3$).
- The coordinate dimension may exceed the topological dimension
  (`DMSetCoordinateDim`), which is what section E.3 needs.
- Helpers set coordinates from the corner positions (multilinear blocks)
  and from a function per block.

### C.8 Matrices

`DMCreateMatrix` preallocates the block-diagonal stencil couplings plus
the couplings through ghost cells of glued faces. The local-to-global
mapping sends a ghost index to the neighbour's global index; PETSc
mappings cannot carry signs, so the signs come as a companion array
(`DMBlockStagGetLocalToGlobalSigns`) and the assembling code multiplies.
DecLib's COO assembly does that in its generated fill kernels (H).

### C.9 Tests, documentation and the way into PETSc

As in the extruded grids plan: the sources live in DecLib (`petsc/blockstag/`),
written to PETSc's conventions, compiled into the library and registered
with `DMRegister` when the PETSc in use has no `DMBlockStagCreate`; the
same sources, with PETSc tests (`src/dm/impls/blockstag/tests`), a
tutorial and manual pages, are the merge request to PETSc. The merge
request needs Chris's GitLab account (question M.6). Checked for the
extruded plan: a DM type registers from outside PETSc with the installed
private headers.

---

## D. The DecLib backend

### D.1 Topology

`block::Topology<Dim>` (working name) implements the `Topology` interface
on a `DMBlockStag`. It holds one `stag::Topology<Dim>` per block (wrapping
the block's `DMStag`, not owning a second one), the connectivity, the
classification of block edges and vertices, and the Betti numbers of the
layout (B.6). `create_compatible_dm(k, dof)` returns a `DMBlockStag` with
the sign rule of the stratum set from the form type.

### D.2 Form spaces and forms

A form on a block grid is one global vector and one local vector of the
`DMBlockStag`. Per block it is exactly a single-block form: owned values,
ghost layers, natural data and exterior values where the block has walls.
`form.block(b)` gives that view. The de Rham maps, `from_function`, norms
and pairings run block by block; norms and pairings count each interface
cell once (weights by share).

On glued faces the ghost layers hold the neighbour's values (halo), not
natural data or exterior values. The extrusion's inflow logic, which reads
exterior values on the upwind side of a wall, reads the neighbour's
values there without change.

### D.3 Kernels

A generated kernel runs over one block with that block's arrays, boxes
and tables; a block grid runs it once per block that the rank holds. The
kernel interface does not change. Exchanges are run by the library
between kernels (H). Many small blocks cost one launch per block and
kernel; batching blocks of equal size into one launch is a later
optimization (question M.19).

### D.4 Layouts per side

Today one `AxisLayout` covers both walls of an axis. A block may have a
wall at one end of an axis and a glued face at the other, and a glued
face must have regular cells for the across-the-interface stars (F.2).
So `AxisGrid` gets a layout per side, with `Glued` as the layout of a
glued face (uniform primal cells, the half dual cell being one part of a
regular dual cell). This is the same internal layout description that the
extruded grids plan introduces for its backends; whichever plan gets there
first builds it, the other uses it.

---

## E. Geometry: mapped blocks and embedded manifolds

### E.1 Block geometries

`block::Geometry` holds one geometry per block (rectilinear, analytic or
polynomial map), all into the same $\mathbb R^m$. At setup it checks that
the blocks agree on every shared vertex (to a tolerance) and, for
polynomial geometries, on the whole shared face. A rectilinear block is a
mapped block with a constant diagonal Jacobian, so mixed grids are fine.

### E.2 Interface flag

Each glued face is *smooth* or *kinked*: smooth if the coordinate lines
crossing it have a continuous tangent (to a tolerance relative to the
cell size) and the spacing is regular across it, kinked otherwise. The
flag is computed from the geometry and can be overridden (question M.11).
It selects the star treatment (F) and the projection (B.3). Faces of the
cubed sphere are kinked; faces between rectilinear blocks of equal spacing
are smooth.

### E.3 Topological dimension below geometric dimension

For one block and for many: maps $F : [0,1]^n \to \mathbb R^m$,
$n \le m \le 3$ (question M.14).

- Measures and metric from the $m \times n$ Jacobian: $g = J^T J$,
  cell measures $\sqrt{\det(J_A^T J_A)}$ (the formulas `MappedGeometry`
  already documents). Tangent vectors push forward with $J$, covectors
  with $J g^{-1}$ (the pseudo-inverse transpose), which replaces the
  inverse Jacobian in the Piola proxies and in the extrusion's velocities.
- `FormFunction`s are evaluated at points of $\mathbb R^m$ with components
  in the ambient basis; the de Rham maps pair them with the tangent
  vectors of the cells. For a hypersurface ($m = n + 1$) the readings that
  need a conormal or a normal (fluxes through edges of a surface, a
  density times the oriented area, the Coriolis 2-form $2\Omega \cdot N$)
  take it from the block frame, $N \propto \partial_1 F \times \partial_2 F$;
  consistency between blocks is the sign rule of B.5, so no global normal
  field is needed, and none exists on non-orientable layouts.
- Stars: every scheme that reads the metric tensor works with $g = J^T J$:
  `Galerkin` (checked below), `DiscreteGeometric`, `MetricAveraged`,
  `Collocation`. `Diagonal` and the rectilinear high-order stars need
  orthogonal coordinates, as today.
- Bundle-valued forms keep components in the ambient basis
  ($\mathbb R^m$-valued forms with the trivial connection). The tangent
  bundle with its Levi-Civita connection is not in this plan (M.16, N).
- Output: coordinates with $m$ components in checkpoints, surface plots in
  `declib.post` (J).

Checked (`run_cubed_sphere.py`): six blocks with the equiangular gnomonic
map, $3 \times 2$ Jacobians, Whitney mass stars per block with
$g = J^T J$, glued. Betti numbers $(1, 0, 1)$; the eigenvalues
$l(l+1)$, $l = 1, 2$, of the Laplacian on 0-forms and on 1- and 2-forms
converge at second order (relative errors $9.5 \times 10^{-4}$ and
$1.3 \times 10^{-3}$ at 32 cells per block edge).

### E.4 The cubed sphere

A factory, `block::cubed_sphere(N, radius, projection)`, returns the
topology (six blocks, eight extraordinary vertices of valence 3) and the
analytic geometry (equiangular gnomonic by default, equidistant as an
option). The coordinates are not orthogonal and all twelve glued faces are
kinked, so the stars are the non-diagonal ones, one-sided (F.1), with the
exact projection (B.3).

---

## F. Hodge stars at interfaces

The request asks for both options. They differ in what a block star reads.

### F.1 One-sided

Each block builds its star as if the interface were a wall (its wall
closure), and the coupled star is the assembled one,
$\star_g = E^T \star_b E$: symmetric positive definite whenever the block
stars are. The sparse direction is block-local plus one exchange; the
inverse direction is block-local with the local projection, or the
preconditioned solve of B.3.

### F.2 Across the interface

The block star reads the neighbour's cells through the halo, and uses the
interior stencil for the whole dual cell at the interface. On a smooth,
regular face this is the single-block star of the merged grid (the
interface disappears). It needs the `Glued` layout on the face (D.4) and a
halo as deep as the stencil. Its inverse is the Krylov solve the
high-order stars already use (preconditioned by the diagonal star), with a
halo exchange per iteration.

It is not defined where the grid is not logically rectangular or not
smooth: across kinked faces, and for stencil entries that would cross an
extraordinary block edge or vertex. There the stencil is truncated
symmetrically, by the rule `Pam` and `Full` use at walls today: a coupling
is kept only if both cells see each other through one regular chart, and
the weight of every removed coupling moves to the diagonal. The star stays
symmetric, positive definite, and exact for constants. On a kinked face
this reduces the across option to the one-sided one.

### F.3 Measured

`run_ho_interface.py`: a ring of two 1D blocks, DecLib's own star
matrices, the largest relative error of the eigenvalue pairs
$(\pi m)^2$, $m = 1, 2$, at 96 cells per block, and the rate.

| Star | Across (interior stencil) | One-sided, `UniformPrimal` | One-sided, other layouts |
| --- | --- | --- | --- |
| `Diagonal` | $3.6 \times 10^{-4}$ (2.0) | the same matrix | 2.1 to 2.2 |
| `Full`, order 4 | $1.4 \times 10^{-7}$ (4.0) | $7.6 \times 10^{-6}$ (3.0) | $1.2 \times 10^{-5}$ to $1.0 \times 10^{-4}$ (3.0) |
| `Full`, order 6 | $8.5 \times 10^{-11}$ (6.0) | $6.4 \times 10^{-6}$ (3.0) | $1.2 \times 10^{-5}$ to $1.0 \times 10^{-4}$ (3.0) |
| `Sbp` and collocation `Mass`, order 4 | $1.7 \times 10^{-7}$ (4.0) | $2.8 \times 10^{-7}$ (4.5) | $1.5 \times 10^{-6}$ (4.8, `UniformDual`) |
| MGD mass, order 4 | $2.2 \times 10^{-10}$ (6.0) | $2.3 \times 10^{-10}$ (6.1) | $2.3$ to $2.9 \times 10^{-10}$ |
| MGD mass, order 6 | round-off from 48 cells | round-off from 48 cells | the same |

With blocks of different spacing (ratio 2), where no interior stencil
exists, the one-sided rates are the same.

Reading: one-sided costs nothing for the mass-type stars (their wall
closures are accurate, and the glued MGD space is a conforming Galerkin
space), and it costs `Pam` and `Full` their order (the decoupled wall
vertex row is first order, as at a Neumann wall today).

### F.4 Design

`HodgeOptions::interface` with `OneSided`, `Across` and `Auto` (default):

| Scheme | `Auto` on a smooth regular face | `Auto` on a kinked face or next to an extraordinary edge |
| --- | --- | --- |
| `Diagonal` | the same either way | one-sided (needs orthogonal blocks) |
| `Galerkin` (Whitney, MGD), `DiscreteGeometric`, `MetricAveraged` | one-sided | one-sided |
| `Sbp`, `Collocation` | one-sided | one-sided |
| `Pam`, `Full` | across | truncated (F.2) |

`Across` is offered for `Sbp`, `Collocation` and the MGD stars on smooth
faces as well (interior rows everywhere), for comparison and for uniform
periodic-like grids cut into blocks only for parallel or layout reasons.
Cross-paired variants follow their mass star: the pairing matrix $P$ of a
cross-paired star is metric-free and is assembled like the star.
Materials and boundary stars follow the same two options. What is not
measured, and is the first task of the star step: `Pam` and `Full` across
a face in 2D and 3D with the tensor-product stencil, the truncation at
extraordinary vertices, and one-sided high-order stars on mapped blocks.

### F.5 Stars that work with a local projection

Chris's questions of 2026-12-26: do the one-sided high-order stars work
with a local projection, and can metric-averaged and discrete geometric
stars be found that do?

**The criterion.** By B.3 the local projection is the exact one if and
only if, in each block star, the rows of the interface cells couple only
interface cells, with the same tangential block on both sides up to the
shares. A star with such rows needs no solve with the assembled star: its
inverse is block-local inverse stars plus one exchange.

**One-sided high-order stars** (`run_ho_local_projection.py`: the ring of
two 1D blocks of $N$ and $2N$ cells, DecLib's matrices, the Laplacian on
1-forms, whose codifferential goes through the inverse star of 0-forms;
96 cells in the coarser block):

| Star | Exact projection | Local projection | Inverse stars differ by |
| --- | --- | --- | --- |
| `Diagonal`, `Pam`, `Full` (4 and 6), every layout | the same | the same | round-off |
| `Sbp`, collocation `Mass` (4), both uniform layouts | the same | the same | round-off |
| MGD mass, order 2 (Whitney) | $2.2 \times 10^{-4}$ (2.0) | $2.3 \times 10^{-4}$ (2.0) | 8 to 10% |
| MGD mass, order 4 | $1.2 \times 10^{-10}$ (6.0) | $1.4$ to $64 \times 10^{-7}$ (3.0) | 4 to 6% |
| MGD mass, order 6 | round-off | $0.8$ to $6.3 \times 10^{-6}$ (3.0) | 1.5 to 4.4% |

So yes for `Pam`, `Full`, `Sbp` and the collocation `Mass` star on
rectilinear blocks: their wall rows are decoupled along the normal, the
local projection is exact, and the accuracy is that of the one-sided star
itself (F.3: `Full` third order, `Sbp` its full order). No for the MGD
mass stars: their wall rows couple to the interior, the two parts of a
dual cell differ at first order in $h$, and the local projection caps the
eigenvalues at third order; they keep the exact projection. On mapped
blocks the collocation star has cross-metric terms and is in the same
position as the low-order stars below.

**Low-order stars on mapped blocks.** The discrete geometric and
metric-averaged stars are diagonal for degrees 0 and $n$, so only the
middle degrees matter. For an interface edge $e$ in 2D the row of $e$ can
be diagonal and consistent only if the piece of its dual edge in each
block is normal to $e$: then the two pieces are collinear, the dual edge
is straight across the interface (the kink disappears from it), and the
pieces are in the ratio of their lengths. The cell point of the cells next
to a glued face is free in the discrete geometric construction (its
identity $\sum_i b_i a_i^T = V I$ holds for any cell point in 2D), so:

1. move the cell point of each cell next to a glued face onto the normal
   of its interface edge through the edge midpoint (a position-dependent
   version of what `ShiftedDual` does at walls);
2. among the symmetric cell matrices that are exact for uniform fields
   ($M A = B$), take the one whose row of $e$ is diagonal:
   $M = |b_e|/|a_e| \oplus M'$, with $M' = B'(A'^T B')^{-1} B'^T$ plus a
   stabilization on the complement of $A'$ (it exists when $A'^T B'$ is
   positive definite).

First probe (`run_decoupled_star.py`, NumPy, 2D, cells flattened to their
planes):

| Grid | Star | Local against exact projection | 2-form eigenvalues |
| --- | --- | --- | --- |
| two mapped blocks, smooth and kinked interface | standard (cell point at the centre) | differ by 0.12 to 0.14 | second order with exact |
| the same | decoupled | identical ($5 \times 10^{-16}$) | second order (1.93 at 32 cells), errors 6 to 12% below the standard star |
| cubed sphere | standard | differ | exact 2.0; local 1.4 |
| cubed sphere | decoupled, except at the 24 block-corner cells | differ only through the corner cells | exact 1.8; local 1.8, 20% above exact |

At the corner cells of the cubed sphere both edges of the cell are
interface edges meeting at 120 degrees, the two normals meet at the
opposite corner of the cell, and no valid cell point decouples both; the
probe decouples one of them there.

**The study** (step 4a, before the mapped-block step, offline like the
first steps of the collocation plans):

- the discrete geometric star: the decoupled member in 2D and 3D, edges
  and faces; in 3D an interface edge belongs to two interface faces, so
  the tangential blocks of the two sides must agree, which the freedom of
  the cell point's distance along the normal can arrange (mirror-image
  cell points give weights of one half); positivity margins against skew;
  materials;
- the metric-averaged star: it is a point stencil whose dual cells come
  from the reference centres, so the same idea needs the dual vertices of
  the first cell layer shifted along the face by the local skew
  ($-\tfrac h2\, g^{\xi\eta}/g^{\xi\xi}$ in reference coordinates) and
  a symmetric stencil for the rows next to them; the alternative is block
  maps that meet glued faces orthogonally, for which the cross terms on
  the face vanish (a conformal cubed sphere is one);
- block corners where interface edges meet at an angle far from a right
  one (the cubed sphere, O-grids): a local closure, or the exact
  projection confined to those cells;
- the dual-side variants (`sparse_from = Dual`), where the explicit
  direction is the one from dual forms and the exchange is the average;
- walls: the same closure at a wall would make essential conditions and
  the wall rows local as well;
- accuracy on the cubed sphere against the standard stars with the exact
  projection, 2D and a 3D shell, to at least 64 cells per block edge.

If the study finds second-order decoupled stars for both schemes, they
become the interface closure of the discrete geometric and metric-averaged
stars, and the `Local` projection is exact for them (question M.23).

---

## G. Operators

### G.1 Linear operators

| Operator | Block operator | Exchange |
| --- | --- | --- |
| $d$ on primal-hosted forms | unchanged | none |
| $d$ on dual-hosted forms | unchanged, zero natural data on glued faces | sum and split |
| $\star$, sparse direction | F | sum and split (one-sided), halo (across) |
| $\star^{-1}$ | F | B.3 |
| codifferential, Hodge Laplacian | compositions | from their parts |
| topological pairing, inner products, cross pairing | per block | interface cells counted once |
| trace, boundary $d$, boundary stars and pairings | on walls only, per block | boundary cells on an interface: as B.7 |
| covariant exterior derivative (trivial connection) | unchanged | as $d$ |

### G.2 Nonlinear operators

| Operator | Reach | Exchange |
| --- | --- | --- |
| primal cup product (wedge of straight forms) | cell-local | none; Leibniz holds as on one block |
| pointwise algebra, valuewise functions | cell-local | none |
| adjoint cup (straight with twisted), Whitney cup (twisted with twisted) | one cell, both complexes | halo of width 1, then the result's projection |
| interior product by extrusion, Lie derivative | the reconstruction's stencil along pencils or blocks, upwind side | halo as deep as the stencil; face fluxes made single-valued by $P$ |
| limiters, `FluxLimiter`, `FaceValue`, `NeighbourExtremum` | neighbourhoods of faces | halo; bounds and factors on interface faces computed once (averaged or taken from the upwind block) |
| TRiSK operators ($R$, $W$, $Q$, $\Phi$, `TriskQ`, mass flux ratio, kinetic energies) | the cells around an edge or vertex | halo of width 1; G.4 at extraordinary vertices |
| well-balanced reference states | as the reconstruction | as the reconstruction |

A flux on a glued face is computed by both blocks from the same halo
data, so the two values agree to round-off on smooth faces; the average
makes them identical, which keeps conservation exact and the copies
conforming.

### G.3 Reconstructions across kinked faces

A pencil that crosses a kinked face follows the neighbour's coordinate
line, which continues it topologically but not smoothly. High-order
one-dimensional reconstructions assume a smooth map along the pencil, so
their order drops at such faces (expected: second order; not measured).
Two options:

- *topological halo* (default first): copy the neighbour's cells; exact
  conservation and structure; reduced order at kinked faces;
- *interpolated halo* (later, if the measurements of step 6 ask for it):
  ghost values for the reconstruction are interpolated onto the
  continuation of the block's own coordinate lines, as cubed-sphere
  finite-volume models do; the flux stays single-valued through $P$, so
  conservation holds, but the halo is no longer a copy.

### G.4 Extraordinary block edges and vertices

A stencil that needs a diagonal ghost cell there sees the mask of C.6 and
uses the closure it already has for a wall corner without exterior data
(shifted or truncated stencils; first-order upwind as the last fallback).
Pencil reconstructions never need diagonal cells. The TRiSK operators are
defined on general polygonal dual cells, so the dual cell around a
valence-3 or valence-5 vertex gets the general weights instead of the
structured table: a small fixed set of special rows per extraordinary
vertex, generated at setup.

---

## H. Differentiability and the stencil language

- The three exchanges are linear maps with exact transposes: the
  transpose of the halo fill is the halo accumulate, $P^T$ is the transpose
  of $P$. They enter the lowered program as exchange steps between
  kernels, at the places where single-block programs already update ghost
  layers between steps. Tangents apply the same exchange; adjoints apply
  the transposed one. The exact projection is a linear solve with a fixed
  matrix; its tangent and adjoint are the same solve (it is a Hodge star
  inverse, which the differentiability plan already handles as an
  operator).
- Kernels are unchanged (D.3), so compiled tangents, gather-form adjoints,
  generated assembly and the cache apply per block.
- Assembly: block fill kernels write COO entries; entries with ghost
  columns on glued faces get the neighbour's index and the sign (C.8);
  $P$ and $P^T$ enter as sparse factors, or the matrix is formed in the
  conforming numbering as $E^T A_b E$.
- Geometry of every block (coordinates of polynomial geometries, materials)
  stays a differentiable input.
- The audit at the end of the plan lists, per operator, the block kernel
  it lowers to and the exchanges around it, as the stencil plan's audit
  does for one block.

---

## I. Solvers and the harmonic space

### I.1 Two ways to solve

- *Broken unknowns*: solve on $W$ with $P^T A_b P + \alpha (I - P)^T \star_b (I - P)$.
  Vectors are the DM's global vectors; operators stay block-structured;
  preconditioners can work block by block. The solution is conforming.
- *Conforming unknowns*: solve $E^T A_b E$ on $V$ (fewer unknowns, no
  $\alpha$, the matrix of the glued grid), then copy with $E$. Better for
  assembled matrices handed to direct solvers or algebraic multigrid.

`LinearSolver` and `NonlinearSolver` get an option; the default is in
question M.21.

### I.2 Preconditioning

Block-local solves combined through the projection (the pattern of B.3)
are a non-overlapping domain decomposition; for stars it is measured to be
enough. For Laplacians and saddle point problems it needs a coarse space
(the layout complex of B.6 is the natural one) or overlap; the geometric
multigrid plan (pull request #224) supplies per-block hierarchies, and the
transfers there commute with $d$ block by block, hence across conforming
interfaces. Coupling the two plans is a step of whichever lands second.

### I.3 Null spaces

`NullSpace::constants` becomes one constant per connected component;
`NullSpace::harmonic(space)` returns the basis of B.6, with the dimension
checked against the Betti number of the layout. Eigenvalue solves of the
Hodge Laplacian report the kernel dimension against the same oracle.

---

## J. Output

- Checkpoints: one group per block with the block's vectors and
  coordinates ($m$ components), plus the connectivity; XDMF with one grid
  per block in a collection, so ParaView shows the whole grid.
- `declib.post`: loads a block grid as a list of blocks with shared
  helpers; mesh and field plots loop over blocks; surfaces in space are
  drawn with pyvista (and with matplotlib in a chart given by the user,
  for example longitude and latitude on the cubed sphere).
- Proxy reconstruction (vector and scalar proxies at points) per block,
  with the pseudo-inverse of E.3 on embedded manifolds.

---

## K. Tests, documentation, measurements

- **Identities**, on every layout of the study plus 3D ones (a brick of
  blocks with random frames, a solid torus, a cubed shell):
  $dd = 0$, $d$ and $\tilde d$ transposes, $\star\star = \pm 1$, symmetry
  and positivity of the coupled stars, Leibniz for the cup product, exact
  conservation of the extrusion, energy conservation of the TRiSK
  operators.
- **Betti numbers**: the kernel dimensions of the Hodge Laplacians equal
  the layout's Betti numbers, straight and twisted, with and without
  walls.
- **One block against many**: a grid cut into blocks (with random frames)
  gives the single-block results to round-off wherever the single block
  exists: diagonal and across-the-interface stars exactly, one-sided stars
  to their order.
- **Convergence**: Poisson and Hodge Laplace problems and eigenvalues per
  star option; transport across interfaces (solid body rotation through an
  O-grid centre, across cubed-sphere corners); shallow water on the cubed
  sphere (Williamson cases 2 and 5, Galewsky).
- **Parallel**: 1, 2 and 4 ranks, both layouts of C.5; device builds.
- **PETSc**: the DM's own tests in PETSc's harness (layout, exchange,
  signs, transposes, coordinates, viewers), in 1D to 3D.
- **Differentiability**: tangent, adjoint and assembled Jacobians against
  finite differences on block grids, per operator family.
- **Documentation**: a user-guide page "Block-structured grids" (building
  a grid, what is stored where, the exchanges, the star options with the
  measured table, walls, the cubed sphere), a theory page section on the
  projection approach and the harmonic space, developer notes on the DM
  and the exchange steps, Python mirrors and examples (Poisson on an
  annulus of blocks, the harmonic form of an annulus, shallow water on the
  cubed sphere).
- **Measurements** kept in the studies folder: exchange cost per operator,
  many small blocks against few large ones, the exact projection's
  iteration counts, the order at kinked faces.

---

## L. Order of work

One pull request per step unless split; each step on Chris's go; each
with tests, documentation and Python mirrors; each differentiable and in
the stencil language.

1. **`DMBlockStag`.** The DM of section C in PETSc form, vendored and
   registered: connectivity from corner ids, classification of block
   edges and vertices, vectors, the halo exchange with index transforms
   and sign rules in 1D to 3D, average and sum-split, the conforming map,
   coordinates with a coordinate dimension, matrices, viewers, options,
   both parallel layouts, PETSc tests and a tutorial. Likely two pull
   requests: 2D with every block on all ranks, then 3D and the balanced
   layout.
2. **Block topology, forms and the linear core on rectilinear blocks.**
   `block::Topology`, form spaces and forms, de Rham maps, layouts per
   side (D.4), exchange steps in the lowered programs, $d$ on both
   complexes, the diagonal star with share weights, pairings and inner
   products, walls with natural and essential data (B.7), Betti numbers of
   the layout, the identity and one-block-against-many tests.
3. **Embedded manifolds on one block.** $m > n$ in `MappedGeometry` and
   its two implementations, de Rham maps and readings with ambient
   components, the metric-reading stars, proxies, checkpoints and plots.
   Tests on single-block surfaces and curves (a cylinder patch, a
   paraboloid, a periodic band).
4. **Mapped blocks and the cubed sphere.** Two pull requests.
   *4a, study:* discrete geometric and metric-averaged stars whose
   interface rows are decoupled, so that the local projection is exact
   (F.5); offline, no library code; it can run at any time before 4b.
   *4b:* `block::Geometry`, the conformity checks, the interface flag, the
   low-order non-diagonal stars one-sided (with the closure of 4a if it
   succeeds), the exact projection with its preconditioned solve and the
   `Local` option, the cubed-sphere factory, Hodge Laplace problems and
   eigenvalues on the sphere.
5. **High-order stars.** One-sided for the MGD, `Sbp` and collocation
   stars (both variants), across the interface for `Pam` and `Full` with
   the symmetric truncation at kinked faces and extraordinary edges,
   `HodgeOptions::interface`, boundary and material stars. Starts with the
   2D and 3D measurements named at the end of F.4.
6. **Transport.** The cup products, the extrusion interior product and
   the Lie derivative with every reconstruction family, limiters and
   `FluxLimiter`, reference states, the closures at extraordinary edges
   and vertices, single-valued interface fluxes. Measures the order at
   kinked faces and decides on the interpolated halo (G.3). Likely split
   by family as in the stencil plan.
7. **TRiSK operators and shallow water on the cubed sphere.** The
   operators on block grids with the polygon rows at extraordinary
   vertices, the example and its test cases.
8. **Solvers.** Both solve paths of I.1, block preconditioners,
   `NullSpace::harmonic` and `harmonic_forms`, eigenvalue solves, assembled
   matrices in both numberings.
9. **Output, performance and audit.** Checkpoints and XDMF, `declib.post`,
   the measurements of K, batching of small blocks if the measurements ask
   for it, the audit of H, and the conclusions written into this file.

Steps 3 and 5 do not depend on each other; 6 and 7 need 4 only for the
cubed-sphere cases.

---

## M. Questions for Chris

Each has a default, which is what the steps do if the question is left
open.

1. **The projection approach, as read above?** Broken storage (duplicated
   interface cells, per-block vectors), block operators unchanged,
   coupling by projections, coupled operators equal to those of the glued
   grid. *Default: yes.*
2. **Which projection by default?** `Exact` (local where the star allows
   it, otherwise the preconditioned solve with the assembled star, about
   ten block solves) or `Local` (always one exchange; first order with
   cross-metric stars at kinked faces, measured). *Default: `Exact`, with
   `Local` as an option.*
3. **Global vectors of the DM.** Broken (duplicated interface cells), with
   the conforming numbering available through a map. *Default: broken.*
4. **Describing the grid.** Corner ids per block as in p4est, with helper
   constructors (brick, annulus, O-grid, cube surface); creation from a
   coarse `DMPlex` later. *Default: as stated.*
5. **Parallel layout.** Each block on its own range of ranks, sized by
   cells, with "every block on all ranks" as an option. *Default: as
   stated.*
6. **PETSc.** Sources vendored in DecLib and registered when PETSc lacks
   the type, the merge request to PETSc from Chris's GitLab account when
   the interface has settled, as proposed for the extruded DM. *Default:
   the same decision as for the extruded DM.*
7. **Names.** Type `DMBLOCKSTAG` (`"blockstag"`), functions
   `DMBlockStag...`; in DecLib the namespace `block` with `block::Topology`
   and `block::Geometry`. *Default: as stated.*
8. **Dimensions.** The DM covers 1D to 3D from step 1; every DecLib step
   tests 2D and 3D. *Default: yes.*
9. **Star defaults per scheme** (table F.4): one-sided for the Galerkin,
   `Sbp`, collocation, discrete geometric and metric-averaged stars;
   across the interface for `Pam` and `Full` on smooth regular faces,
   symmetric truncation elsewhere. *Default: as in the table.*
10. **Layouts per side**, with glued faces always on uniform primal
    positions and walls on any layout. *Default: yes.*
11. **Smooth or kinked faces**: computed from the geometry with a
    tolerance, with an override per face. *Default: yes.*
12. **Reconstructions across kinked faces.** Topological halo first,
    measure on the cubed sphere in step 6, add the interpolated halo only
    if the measured loss matters. *Default: as stated.*
13. **Extraordinary block edges and vertices.** Stencils that would cross
    them diagonally use their wall-corner closures; TRiSK gets polygon
    rows. *Default: as stated.*
14. **Embedding dimensions.** $n \le m \le 3$: curves in the plane and in
    space, surfaces in space. *Default: yes; no $m > 3$.*
15. **Orientation.** From the block frames and the sign rules, with no
    global normal field; non-orientable layouts allowed and tested (a
    Moebius band). *Default: yes.*
16. **Bundle-valued forms on embedded manifolds.** Ambient components with
    the trivial connection only. *Default: yes.*
17. **Cubed sphere.** Equiangular gnomonic map by default, equidistant as
    an option, radius as a parameter. *Default: as stated.*
18. **A block glued to itself** other than by periodicity (a one-block
    Moebius band). *Default: not supported; use two blocks.*
19. **Many small blocks.** One kernel launch per block first; batching by
    block size later if step 9 measures a need. *Default: as stated.*
20. **Order of the steps**, with shallow water on the cubed sphere as the
    driving example. *Default: the order of section L.*
21. **Default solve path.** Conforming unknowns for assembled matrices,
    broken unknowns with the stabilization for matrix-free solves.
    *Default: as stated.*
22. **Blocks under an extruded grid** (a cubed-sphere atmosphere: block
    base, extruded column). Not in this plan, but `DMBlockStag` is written
    so that it can be the base of the extruded DM. *Default: a later plan,
    after both have landed.*
23. **Stars built for a local projection** (F.5). If the study of step 4a
    finds second-order discrete geometric and metric-averaged stars with
    decoupled interface rows, in 2D and 3D and with a closure at block
    corners, make them the interface closure of those stars, so that the
    local projection is exact for them; the MGD mass stars keep the exact
    projection (local caps them at third order). *Default: yes; otherwise
    the exact projection stays for all of them.*

---

## N. Not in this plan

- Non-conforming interfaces (2:1 refinement, hanging nodes), adaptive
  refinement, overset and sliding grids. The study covers the rule for
  2:1 interfaces; a later plan.
- Blocks of different topological dimension coupled together, collapsed
  blocks (polar caps, triangles as degenerate quadrilaterals).
- The tangent bundle of an embedded manifold with its Levi-Civita
  connection, and transport of tangent-valued forms with it.
- Extruded grids over a block base (question M.22).
- Unstructured grids (`DMPlex`), which stay their own item in `TODO.md`.
- Coarsening of the block layout itself in multigrid, dynamic load
  balancing, moving or deforming block layouts.
- Penalty and Lagrange multiplier couplings (the study rules out the
  first and prefers projections to the second).

---

## O. References

Opened for the study or for this plan:

- M. Campos Pinto, Y. Güçlü, *Broken-FEEC discretizations and Hodge
  Laplace problems*, [arXiv:2109.02553](https://arxiv.org/abs/2109.02553).
- M. Campos Pinto, F. Schnack, *Bounded commuting projections for
  multipatch spaces with non-matching interfaces*,
  [arXiv:2303.14449](https://arxiv.org/abs/2303.14449).
- V. Shashkin, G. Goyman, I. Tretyak, *Summation-by-parts finite-difference
  method for linear shallow water equations on staggered curvilinear grids
  in closed domains*, [arXiv:2501.07323](https://arxiv.org/abs/2501.07323)
  (C-grid on the cubed sphere; a projection cures the spurious mode of
  penalty coupling).
- PETSc: `DMStag`, `DMForest` and p4est connectivities, `DMComposite`,
  `PetscSF` ([petsc.org](https://petsc.org/release/manual/dmstag/)).

Cited from memory, not opened for this plan:

- Y. Güçlü, S. Hadjout, M. Campos Pinto, *A broken FEEC framework for
  electromagnetic problems on mapped multipatch domains*, J. Sci. Comput.
  (2023).
- C. Ronchi, R. Iacono, P. Paolucci, *The "cubed sphere": a new method for
  the solution of partial differential equations in spherical geometry*,
  J. Comput. Phys. 124 (1996); W. Putman, S.-J. Lin, *Finite-volume
  transport on various cubed-sphere grids*, J. Comput. Phys. 227 (2007)
  (interpolated halos at panel edges).
- J. Thuburn, C. Cotter, *A framework for mimetic discretization of the
  rotating shallow-water equations on arbitrary polygonal grids*, SIAM J.
  Sci. Comput. 34 (2012); J. Thuburn, T. Ringler, W. Skamarock, J. Klemp,
  *Numerical representation of geostrophic modes on arbitrarily structured
  C-grids*, J. Comput. Phys. 228 (2009) (TRiSK weights on general
  polygons).
- C. Burstedde, L. Wilcox, O. Ghattas, *p4est: scalable algorithms for
  parallel adaptive mesh refinement on forests of octrees*, SIAM J. Sci.
  Comput. 33 (2011) (the connectivity format).
