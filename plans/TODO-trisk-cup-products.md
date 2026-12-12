# Plan: TRiSK operators and straight-twisted / twisted-twisted cup products

**Status: finished.** All five steps are in the library (step 5, open
boundaries, for both grid mappings). The plan is kept as the record of the
design; remaining work is in `TODO.md`.

This file is a plan, not documentation. It describes what to add, how it
builds on the code that exists now, how it is tested and documented, and
the questions for Chris (section K, each with a suggested default). When
the work is done this file is deleted and the matching items of `TODO.md`
are removed or narrowed.

Scope, as requested:

1. The metric-free wedge products that TRiSK-type (curl-form, C-grid)
   schemes use for kinetic energy and potential vorticity, following
   Eldred and Bauer, *An interpretation of TRiSK-type schemes from a
   discrete exterior calculus perspective* (arXiv:2210.07476): mainly
   **W**, **R** and **Phi**, plus the PV flux operator **Q** built from W.
   W must be derived from R so that the TRiSK properties hold. This plan
   works out what changes next to walls so that energy conservation,
   mass-weighted PV (total circulation) conservation and PV compatibility
   still hold exactly.
2. Kinetic energy variants (a modified Phi) that avoid or mitigate the
   Hollingsworth instability (added at Chris's request, 2026-12-08).
3. A general study of straight × twisted ("primal-dual") and twisted ×
   twisted ("dual-dual") cup products, periodic and bounded, aiming at
   exact Leibniz rules together with the (anti)symmetry that makes the
   multiplication operators graded self-adjoint under the topological
   pairing.
4. An energy conserving upwinded mass flux, the DEC form of the depth
   part of Wimmer, Cotter and Bauer (JCP 2020), as an option of the mass
   flux (added at Chris's request, 2026-12-10; F.4).
5. A study of open boundaries: whether the three properties survive as
   balance laws, with mass, energy and total circulation changing only by
   boundary fluxes (added at Chris's request, 2026-12-10; G.4).

Study scripts are in the project files folder, `trisk-study/` (not in the
repository): `complex2d.py` (2D primal and extended dual complexes with
walls), `trisk2d.py` (W from R, shallow water tendencies, both grid
mappings), `whitney2d.py` and `whitney2d_extra.py` (twisted × twisted
products from Whitney triple forms), `q_boundary.py` (boundary q in the
Kelvin wall rule), `adjoint_cup1d.py` (straight ×
twisted products as pairing adjoints of the cup). Every "measured" or
"verified" statement below comes from one of them.

Contents

- A. What exists now
- B. Conventions
- C. Results of the study
- D. Twisted × twisted products: `WhitneyCup`
- E. Straight × twisted products: `AdjointCup`
- F. TRiSK operators: R, W, Q, Phi
- G. Walls (and open boundaries) for TRiSK
- H. Kinetic energy and the Hollingsworth instability
- I. Implementation
- J. Tests, documentation and order of work
- K. Open questions, with suggested defaults

## A. What exists now

- `Wedge` (`include/declib/operators/wedge.hpp`) is a `BilinearOperator`
  that takes a `WedgeScheme`. The only scheme is `CupProduct` (straight ∧
  straight on the complex hosting straight forms), `Plain` (associative,
  Leibniz) or `Symmetrized` (Leibniz, graded commutative, not
  associative). `Wedge::create` throws `TypeError` for any twisted
  argument (`AGENTS.md` asks that this stays until the design exists).
- `src/stag/cup.*`: `CupKernel` applies a list of `CupTerm`s (output
  slot, two input slots with cell offsets, coefficient) per output
  stratum, assembles `fix_left`/`fix_right` by COO, and has a matrix-free
  transpose with atomics. Every product below fits that term format.
- `FiberProduct` handles bundle-valued forms; nothing here changes it.
- Boundaries: dual spaces hold interior dual cells (half and quarter cells
  included); natural data live per `Form` in the ghost layer on the
  *extended dual boundary cells*; essential conditions are constrained
  dofs. `BoundaryFormSpace`, `Trace`, `BoundaryTopologicalPairing` and
  `BoundaryExteriorDerivative` exist. The current cup product on the dual
  complex does not give its result any values on extended cells, so its
  Leibniz rule fails on cells that touch them.
- `GridMapping::twisted_on_primal()` is documented as "the finite-volume
  and TRiSK convention" (mass on primal cells, vorticity on dual cells);
  `straight_on_primal()` is the usual DEC convention.
- `LieDerivative`, the interior product, Hodge stars (diagonal, high
  order, Galerkin, discrete geometric, metric-averaged), the composed
  operator / solver layer and checkpointing are unaffected.

## B. Conventions

Write **S** for the complex that hosts straight forms and **T** for the
one that hosts twisted forms (S = primal, T = dual under
`straight_on_primal()`, the other way round under `twisted_on_primal()`).
A straight k-form and a twisted (n−k)-form share storage, and the
topological pairing `<s, t>` sums their products with the signs of
`TopologicalPairing`. Summation by parts reads

```
<d s, t> = (-1)^(k+1) <s, d t> + <tr s, tr t>_boundary
```

(the boundary term is the one `BoundaryTopologicalPairing` already
implements). The three kinds of product are

| product | result | lives on |
|---|---|---|
| straight ∧ straight | straight | S (exists: `CupProduct`) |
| straight ∧ twisted | twisted | T |
| twisted ∧ twisted | straight | S |

Integrals are of twisted n-forms, so the trilinear forms `∫ a∧b∧c` that
make sense have one or three twisted arguments: types (S, S, T) and
(T, T, T). The identities this plan aims for:

- **Leibniz (L)**: `d(a∧b) = da∧b + (−1)^k a∧db`, with d of the complex
  each form lives on.
- **Graded commutativity (C)**: `a∧b = (−1)^{kl} b∧a` for products of
  the same kind. For straight × twisted it is a definition (twisted ×
  straight is defined from it).
- **Frobenius / pairing compatibility (F)**: `<a∧b, c> = <a, b∧c>` with
  graded signs, for every split of a (S, S, T) or (T, T, T) triple.

(C) and (F) together say that multiplication by a fixed form is graded
self-adjoint under the pairing: `<a∧x, y> = ±<a∧y, x>`. That is the
"(anti)symmetry" of the request, and it is exactly what energy
conservation of a Poisson bracket needs: TRiSK's `W = −W^T` is (C)+(F)
for `Ĩ ∧ (·)` on twisted 1-forms in 2D, and its PV compatibility
`R D̃ = D W` is (L) for `Ĩ ∧ (·)` with `d̃Ĩ = 0`.

## C. Results of the study

1. **Twisted × twisted products with exact L, C and F exist** on
   periodic grids: define the product through a totally graded-symmetric
   trilinear form on T,
   `<ã ∧ b̃, c̃> := τ(ã, b̃, c̃) = Σ_cells ∫ W(ã) ∧ W(b̃) ∧ W(c̃)`,
   with Whitney (cubical, tensor-product) interpolation W on each
   reference cell of T. The integrand is a top form, so τ is metric free.
   (C) and (F) hold by construction; (L) follows from `W d = d W`,
   `∫ d(·) = 0` and summation by parts. Verified to round-off in 2D
   (`whitney2d.py`: all of L for 0∧0 and 0∧1, C, F, periodic, channel,
   box, stretched box). Measured accuracy (periodic, max norm,
   `whitney2d_extra.py`): second order for 0∧0, 0∧1, 0∧2 and 1∧1
   (rates 1.88–1.96 at n = 16 → 32).
2. **TRiSK's combinatorial operators are this product with Ĩ**:
   `R = Ĩ ∧ (·)` on twisted 2-forms has weights 1/4 (TRiSK's combinatorial
   `R = 1/[CV(v)]`), and `W = Ĩ ∧ (·)` on twisted 1-forms equals the W that
   Thuburn et al. (2009) derive from that R, entry by entry (verified,
   periodic and bounded).
3. **Straight × twisted products with exact L and F exist**: define them as
   the pairing adjoints of the straight × straight cup,
   `<a ∪ b, c̃> =: <a, b ∧ c̃>`. (F) holds by construction and (L) follows
   from the Leibniz rule of the cup and summation by parts. With the
   symmetrized cup, multiplication by a straight form is graded
   self-adjoint and the products are second order; the combinatorial
   TRiSK kinetic energy wedge (Phi = 1/2) is this product.
4. **W from R is unique** on the TRiSK stencil (edges of the two twisted
   cells next to an edge): the linear system "PV compatibility +
   antisymmetry" has a unique solution for every R tested (combinatorial
   and metric, uniform, stretched, off-centre dual vertices, periodic,
   channel, box, both mappings; `trisk2d.py`). On quadrilaterals it is
   the Thuburn closed form `|W_{e,e'}| = |1/2 − Σ R_{c,v}|` over the
   vertices of cell c passed going counter-clockwise from e to e'
   (verified to 4e-15). With the metric R and off-centre dual vertices the
   opposite edge of a cell gets a nonzero weight, so W is not a tensor
   product there.
5. **Walls, mapping I (`twisted_on_primal`, the TRiSK convention)**: with
   no flux as an essential condition (`u = 0` on the half dual edges that
   cross the walls), R distributing each primal cell over the half and
   quarter dual cells, W from R with the wall flux columns dropped and zero
   output on the extended boundary dual edges, and the wall tangential
   circulation `u_b` (the velocity's natural data on the extended boundary
   dual edges) advanced by `∂u_b/∂t = −d_∂ B_w`, where the wall Bernoulli
   values `B_w` (the Bernoulli function's natural data at the wall-edge
   midpoints) are the multipliers that keep `u = 0` on the wall edges:
   **energy, total circulation (mass-weighted PV) and PV compatibility all
   hold to round-off** (box and channel, combinatorial and metric R).
6. **Walls, mapping II (`straight_on_primal`)**: no flux is natural (zero
   flux through the extended boundary dual edges) and the wall tangential
   velocity is an ordinary primal-edge dof. W from R exists and is unique,
   energy and PV compatibility hold, but W has nonzero rows on the wall
   edges, so the energy-conserving Q^TE **does not conserve total
   circulation**. Zeroing the wall rows is impossible (antisymmetry would
   zero the wall columns, and then PV compatibility fails for the flux
   along the wall in the half cells; checked numerically, also with a
   wider stencil). The fix is in Q, not W: for pairs (wall edge,
   interior edge) use q of the interior edge only, and for pairs of wall
   edges use the mean of q over that wall loop. Then **all three hold to
   round-off** (box, stretched box, off-centre, channel with two loops).
   Chris's alternative (2026-12-09), local instead of the loop mean: q is
   a twisted 0-form, so it has natural data on the extended boundary dual
   vertices (the wall-edge midpoints), set from the initial condition
   like the zero wall flux. Using those boundary values in the wall-wall
   pairs keeps all three exact when they are **one constant per wall
   loop** (verified, `q_boundary.py`); boundary values that vary along a
   wall keep energy and PV compatibility but let the total circulation
   drift (relative tendency 5e-4 to 4e-3 in the test).
7. **Bounded products in general** follow one rule, verified for the
   Whitney twisted × twisted product (2D, both mappings) and the adjoint
   straight × twisted product (1D, both mappings):
   - (L) holds exactly once the result carries values on the extended
     boundary cells of its complex, set to the **boundary product of the
     traces** `tr(a ∧ b) = tr a ∧_∂ tr b` (the same construction one
     dimension down, on the boundary manifold).
   - (F) holds exactly with the domain pairing when the arguments have no
     extended boundary cells; when an argument lives on the complex with
     extended cells (natural data), (F) holds up to a boundary pairing
     term, which vanishes when that argument's natural data are zero
     (such as zero wall flux) and is otherwise exactly the boundary
     pairing of the traces (verified in 1D).

## D. Twisted × twisted products: `WhitneyCup`

### D.1 Definition

For twisted ã (degree k) and b̃ (degree l), k + l ≤ n, the product is the
straight (k+l)-form on S whose value on the S cell s is

```
(ã ∧ b̃)(s) = τ(ã, b̃, δ̃_{s*}),     τ(ã, b̃, c̃) = Σ_{T top cells Q} ∫_Q W(ã) ∧ W(b̃) ∧ W(c̃)
```

where s* is the T cell of degree n−k−l that pairs with s, δ̃ its unit
cochain, and the pairing sign of `TopologicalPairing` is applied. On a
tensor-product cell every factor splits by axis: each axis is spanned by
exactly one of the three forms (otherwise the wedge vanishes), that form
contributes its cochain value, the other two contribute 1D hats, and

```
∫_0^1 φ_p φ_q = 1/3 (p = q),   1/6 (p ≠ q)
```

So every coefficient is a product of 1/3 and 1/6 over the axes, times the
shuffle sign of the three axis sets. Examples (2D, unit cell): 0∧0 is the
bilinear-element mass average (2:1:1:2)/6 per axis; `Ĩ ∧ x̃²` is R with
weights 1/4; `Ĩ ∧ x̃¹` gives ±1/4 for each pair of perpendicular edges of a
cell and 0 for parallel ones (the 4-point C-grid Coriolis average).

### D.2 Properties

- Metric free: reads only the T cell structure (no geometry at all, not
  even the position of dual vertices), so it is the same on rectilinear
  and mapped geometries.
- (L), (C), (F) exact on periodic grids (C.1). Not associative.
- Second order (C.1).
- `Ĩ ∧ (·)` is a cochain map T^k → S^k (degree-preserving and commuting
  with d) whose pairing adjoint is ±itself. This is the n-dimensional
  generalization of the TRiSK pair (R = degree n, W = degree n−1).

### D.3 Walls

- Mapping I (T = primal, no extended cells on T; S = dual with extended
  cells): (C) and (F) exact with the domain pairing. The result's values
  on the extended dual cells are the boundary product of the traces
  (2D: on the wall-edge midpoints `∫_e tr ã tr b̃`, on the boundary dual
  edge of a wall vertex `Σ_e ∫_e φ_v tr ã tr b̃`, signed by the wall
  orientation). With them (L) is exact (verified, box and channel).
- Mapping II (T = dual with extended cells; S = primal): the T forms'
  natural data enter τ through the half cells and the extended cells are
  ordinary cells of the Whitney complex. (L) exact with no extra values
  (S has no extended cells); (F) exact when the third argument's natural
  data vanish, otherwise up to the boundary pairing term (verified).

## E. Straight × twisted products: `AdjointCup`

### E.1 Definition

For straight b (degree k) and twisted c̃ (degree l), k + l ≤ n:

```
<a, b ∧ c̃> := <a ∪ b, c̃>    for every straight a of degree n−k−l
```

with `∪` the existing `CupProduct` on S (`Symmetrized` by default, K.4).
Twisted × straight is `c̃ ∧ b := (−1)^{kl} b ∧ c̃`. The stencil is the
transpose of the cup's: e.g. in 1D with the symmetrized cup,
`(b⁰ ∧ c̃¹)_i = b_i c̃_i`, `(b⁰ ∧ c̃⁰)_{i+1/2} = (b_i + b_{i+1}) c̃_{i+1/2} / 2`,
`(b¹ ∧ c̃⁰)_i = (b_{i−1/2} c̃_{i−1/2} + b_{i+1/2} c̃_{i+1/2}) / 2`. In 2D,
`b¹ ∧ c̃¹` on the T cell dual to vertex v is `Σ_{e∋v} b_e c̃_e / 2`: the
combinatorial TRiSK kinetic energy wedge.

### E.2 Properties

- (F) with the cup exact by construction; (L) exact on periodic grids
  (C.3). With `Symmetrized`, `x̃ ↦ b ∧ x̃` is graded self-adjoint
  (its adjoint is `a ↦ a ∪ b = ± b ∪ a`); with `Plain` it is not, and
  the mixed-degree products are one-sided (first order).
- Metric free; associativity inherited from the cup only for `Plain`.

### E.3 Walls

- Mapping II (S = primal, no extended cells; T = dual): every T value
  that the pairing does not reach (T's extended cells) is set to the
  trace product (1D: `b_0 c̃(x=0)` at the boundary point). Then (L) and (F)
  are exact (verified in 1D; to be checked in 2D and 3D by the tests).
- Mapping I (S = dual with natural data; T = primal): the cup on S reads
  S's natural data, so (F) carries the boundary pairing term (zero when
  those data vanish); (L) exact (verified in 1D).

### E.4 Leaving the existing cup alone, except at walls

`CupProduct` on the dual complex will give its result values on extended
cells by the same trace rule (K.9), which makes its Leibniz rule exact up
to the wall too. On the primal complex nothing changes.

## F. TRiSK operators: R, W, Q, Phi

Two-dimensional only (n = 2), either grid mapping, rectilinear and mapped
geometries. Names below are placeholders (K.8). Notation follows
arXiv:2210.07476: h̃ twisted 2-form (mass), u straight 1-form
(circulation), F̃ = δH/δu twisted 1-form (mass flux), B = δH/δh straight
0-form (Bernoulli), η = d u + f straight 2-form (absolute vorticity), q̃
twisted 0-form (PV) on the S 2-cells.

### F.1 R: twisted 2-forms → straight 2-forms

`(R h̃)_c = Σ_{c̃} R_{c̃,c} h̃_{c̃}`, columns summing to 1 (mass
preserving: `Σ_c (R h̃)_c = Σ h̃`, so `Σ_c q_c (R h̃)_c = Σ_c η_c`).

- `Combinatorial`: `R = 1/[CV]` (1/4 on quadrilaterals) = `Ĩ ∧_Whitney`.
- `Metric`: `R_{c̃,c} = |c̃ ∩ c| / |c̃|`, from the sub-cell measures the
  geometries already compute (rectilinear products of 1D fractions;
  mapped: quadrature on the four sub-quadrilaterals).

Under `twisted_on_primal()` with dual vertices at cell midpoints (the
default rectilinear layout) the two coincide; they differ on dual-uniform
and shifted wall layouts, on mapped geometries, and under
`straight_on_primal()` on stretched grids.

### F.2 W: twisted 1-forms → straight 1-forms, derived from R

W is the unique operator on the TRiSK stencil with `S_D2 W = R T_D2` and
`W = −W^T` (C.4). On quadrilaterals, per twisted cell c with edges
e_1..e_4 counter-clockwise and the S 2-cells (vertices) v_k between e_k and
e_{k+1}:

```
W_{e_a, e_b} += σ(e_a, e_b) (1/2 − Σ_{k = a}^{b−1} R_{c, v_k})
```

with σ the pairing and orientation signs (fixed in the implementation by
checking the two identities, as the study does). With `Combinatorial` R
this is `Ĩ ∧_Whitney` on 1-forms (parallel edges get 0). Half and quarter
cells (mapping II) use the same rule with their own vertex lists; wall
handling is in G.

### F.3 Q: the PV flux

`Q(q̃) x̃` for twisted 1-forms x̃, built on W's stencil:

- `EnergyConserving` (Q^TE): `Q_{e,e'} = W_{e,e'} (q_e + q_{e'}) / 2`,
  antisymmetric for every q, `Q(1) = W`.
- `Accurate` (Q^accur): `Q_{e,e'} = q_e W_{e,e'}`; not antisymmetric.
- Potential-enstrophy and doubly conserving variants (Q^PE, Q^DBL) are a
  question (K.6).

`q_e` averages q over the two S 2-cells at the ends of the twisted edge
partner of e (`QEdgeReconstruction::Centered`).

**APVM edge reconstruction** (added at Chris's request, 2026-12-09):
`QEdgeReconstruction::Apvm` replaces the centred edge value by the
anticipated potential vorticity method of Sadourny and Basdevant (1985),
as used in TRiSK by Ringler et al. (2010):

```
q_e^APVM = q_e − τ (u · ∇q)_e
```

- `(u · ∇q)_e` has two parts. The twisted edge partner of e joins the two
  S 2-cells that hold q on either side of e, so along it the velocity is
  the TRiSK tangential velocity `v_e` (W applied to the flux, divided by
  the edge depth, as in MPAS) and the gradient is `(d̃q)_e` over its
  length (q's natural data at wall-edge midpoints close the half edges).
  Along e itself the velocity is `u_e` (the circulation over the edge
  length) and the gradient is the difference of q averaged to e's two end
  vertices (over the S 2-cells around each, like MPAS's cell PV), over
  the edge length.
- τ, the anticipation time, is the scale-invariant choice of Chen,
  Gunzburger and Ringler (2011, arXiv:1010.2723), τ = c |e| / |u|_e with a
  user constant c and `|u|_e` the speed from `u_e` and `v_e` (Chris's decision, K.14): no dt needed, the same on every
  refinement, consistent with time stepping living in user code. No
  fixed-τ option.
- Properties: Q^TE keeps its symmetric factor `(q_e + q_e')/2`, so energy
  stays exact; a uniform q has zero gradient, so `Q(1) = W` and PV
  compatibility hold; potential enstrophy is dissipated at the grid
  scale, which is its purpose. In the Kelvin wall rule, wall–interior
  pairs use the APVM value of the interior edge and wall–wall pairs keep
  the boundary q, so total circulation stays exact. Works with
  `Accurate` Q too.
- Q then depends on u through `q_e^APVM`, so `TriskQ` becomes a
  `NonlinearOperator` of (q̃, u, F̃) with that rule: exact Jacobian
  (the |u| in τ is differentiable away from u = 0, with a small
  regularization), plus a frozen-coefficient Picard option, as for `LieDerivative`.
- Tests: energy exact and enstrophy decreasing for `Apvm` in the shallow
  water tests; `q = 1` kept; total circulation exact with each wall rule;
  convergence of a smooth PV advection test (APVM adds an O(τ) = O(h) term, so the
  measured order with `Apvm` is expected to be one).

**WENO edge reconstruction** (added at Chris's request, 2026-12-09,
simplified on his suggestion the same day): `QEdgeReconstruction::Weno`
treats q as a cell quantity, one value per S 2-cell, and reconstructs it
to the edge with the usual one-dimensional finite-volume WENO face
reconstruction, the upwind version of `Centered`. The centred value
averages the two S 2-cells that share e (the ends of its twisted edge
partner); `Weno` uses the pencil of S 2-cells through them, along the
axis normal to e, upwinded by the sign of the velocity across e (the
TRiSK tangential velocity `v_e` above). It reuses the extrusion
reconstruction kernels of `src/stag/interior.*` (WENO3 and WENO5 now;
the TENO and other variants of `TODO-extrusion-reconstructions.md` as
they land), in index space on rectilinear and mapped grids.

- Walls: a pencil that reaches a wall reads q's natural data at the
  wall-edge midpoint as its last point, the way the extrusion reads
  dual-hosted forms next to walls.
- Properties: the factor `(q_e + q_e')/2` stays symmetric, so energy stays
  exact; WENO reproduces constants, so `Q(1) = W` and PV compatibility
  hold; the wall rules keep total circulation exact (wall–interior pairs
  use the interior edge's WENO value, wall–wall pairs the boundary q);
  potential enstrophy is dissipated near steep PV gradients only.
- `TriskQ` then depends on u through the upwind side, so it is a
  `NonlinearOperator`; Jacobian: frozen-weight Picard by default, exact
  where the weights are differentiable (the decision made for the
  extrusion reconstructions).
- `weno_epsilon` and the WENO order follow the extrusion options
  (`InteriorScheme`), so one option type serves both.
- Tests: energy exact, `q = 1` kept, circulation exact with each wall
  rule; a PV front advected without the overshoots of `Centered`; order
  3 (WENO3) / 5 (WENO5) for the edge values alone on a smooth field (the
  whole scheme stays second order).

A `TriskPotentialVorticity` helper returns `q = η / (R h̃)` as a twisted
0-form (pointwise ratio of two straight 2-forms, the existing pointwise
algebra). With `Centered` edge values Q is a `BilinearOperator`
(q̃, x̃) ↦ straight 1-form with exact Jacobians in both arguments; with
`Apvm` or `Weno` it is the `NonlinearOperator` described above.

### F.4 Phi: the kinetic energy wedge and the mass flux

Phi is a straight × twisted product of complementary degrees,
`K̃ = ½ Phi(u, ⋆u)` (twisted 2-form), with the energy pairing
`H_K = <h̃, I K̃>`-style Hamiltonian of the paper and the mass flux derived
from it: for a diagonal star, `F̃ = ⋆u ⊙ (Phiᵀ(I h̃))` (edge depth
`h_e = Σ_c Phi_{c,e} h_c/|c|`). Requirements:

- columns sum to 1 (`Σ_c Phi_{c,e} = 1`): the integral of the wedge is the
  pairing, `Σ_c Phi(u, ỹ)_c = <u, ỹ>`, and `h_e` of a constant depth is
  that depth;
- per-cell symmetric positive semidefinite quadratic forms (H.2) so that
  K ≥ 0.

Variants: `Combinatorial` (1/2 = `AdjointCup` with the symmetrized cup),
`Metric` (`|c ∩ diamond_e| / |diamond_e|`), and the Hollingsworth variants
of H. Energy conservation holds for every Phi as long as F̃ is derived
from the same Phi; Phi only affects accuracy and stability. At walls the
column rule fixes the weights: a wall edge's half diamond lies in one cell
(mapping I, weight 1, though there `u = 0` on wall edges anyway) or is
split between two half cells (mapping II).

`KineticEnergy` is a `NonlinearOperator` u ↦ K̃ with exact Jacobian
`u ↦ Phi(·, ⋆u) + Phi(u, ⋆·)`; `MassFlux` is a `BilinearOperator`
(h̃, u) ↦ F̃, linear in each argument, so both slot into the composed /
solver layer.

**Upwinded mass flux (energy conserving).** Added 2026-12-10 at Chris's
request ("Add the depth part to DecLib"): the DEC form of the depth part
of Wimmer, Cotter and Bauer (JCP 401, 2020, 109016, arXiv:1901.06349,
eqs 2.3.8-2.3.9, their lowest-order lumped form). With the face ratio
`r_e = ĥ_e / h_e`, where `ĥ_e` is the density of h̃ reconstructed at the
twisted edge e along its normal and upwinded by the sign of `F̃_e`, and
`h_e` is Phi's edge depth:

```
∂h̃/∂t = −d̃ (r ⊙ F̃),     ∂u/∂t = −Q(q̃) F̃ − r ⊙ d B
```

- `ĥ_e` from the extrusion reconstructions (upwind, WENO, the later TENO
  and limiter variants, `FaceBound::Positive`), the same reuse of
  `src/stag/interior.*` as the WENO edge q of F.3. `Centered` gives
  `r = 1` with the `Combinatorial` Phi and is the default, so the three
  exact properties below stay the default behaviour.
- Q keeps the unmodified F̃; the Hamiltonian, Phi, `KineticEnergy` and
  `MassFlux` do not change. `r ⊙ F̃ = i_X h̃` with `X = F̃ / h_e` (their
  recovered velocity).
- Energy is exact for every reconstruction:
  `<F̃, r ⊙ dB> + <B, d̃(r ⊙ F̃)> = 0` by summation by parts, because the
  same r multiplies both terms. Mass and periodic total circulation stay
  exact.
- Lost when `r ≠ 1`: PV compatibility (`d(r ⊙ dB) ≠ 0`, so q̃ ≡ 1 is not
  kept; second-order defect for reconstructions of order 3 and up, O(1)
  noise along velocity sign changes for first-order upwind) and Kelvin at
  walls (the wall-loop circulation gets `−Σ r_e (dB)_e`, so the Kelvin Q
  wall rules of G.2 and the `B_w` closure of G.1 no longer make it exact).
  Energy stays exact with either wall closure, since `r ⊙ F̃` vanishes
  where F̃ does.
- Library shape: one operator frozen at the state, `MassFluxRatio(h̃, F̃)`,
  the diagonal map `F̃ ↦ r ⊙ F̃` on twisted 1-forms; the gradient term is
  its pairing adjoint applied to `dB`. One kernel builds r for both, so the
  two cannot differ. r comes from Phi's diagonal edge depth (also for the
  `Metric` and Hollingsworth Phi; no recovery solve). Jacobian: exact for
  the linear rules, frozen-weight Picard for WENO, as for the extrusion.
- Walls: mapping I has no wall fluxes, so r on wall edges does not matter.
  In mapping II h̃ is dual-hosted on cells cut by the walls, where the
  extrusion closures are first order and `advected_density` is not offered;
  set `r = 1` on edges whose stencil reaches a wall unless the cut-cell
  face density is extended (energy stays exact for any r).
- Prototype (uniform periodic C-grid, numpy): energy, mass and circulation
  at round-off for every rule; second order for rules of order 3 and up;
  waves on a mean flow damped, waves about rest untouched; after wave
  breaking TV(h) drops from 4.0 (centred) to 1.4-2.9 at exact energy;
  nothing visible on the smooth double vortex. Study:
  `/mnt/project-files/energy-upwind-dec/` (FINDINGS.md sections 3.2, 3.6,
  5; `swe2d.py`).

### F.5 The shallow water example

`examples/trisk_shallow_water.{cpp,py}`: the Hamiltonian rotating shallow
water equations of the paper written with these operators,

```
∂h̃/∂t = −d̃ F̃,     ∂u/∂t = −Q(q̃) F̃ − d B,     q̃ = (d u + f) / (R h̃)
```

periodic and bounded (both mappings), with a short RK4 run showing energy
and total circulation conserved to time-stepping error and q̃ ≡ 1 kept
when it starts at 1. Time integration stays in user code (no `TS`
wrapping), as for the solvers. The bounded runs compare the two wall
closures side by side (both grid mappings, each `QWallRule`): the
conserved quantities, and the error against reference solutions with
walls (a coastal Kelvin wave in a channel, a steady geostrophic basin
state), since neither closure is settled in the literature. An option
switches on the upwinded mass flux of F.4 (with a steepening wave run
comparing centred and upwinded depth at exact energy).

## G. Walls (and open boundaries) for TRiSK

Both mappings get all three properties (C.5, C.6); they need different
closures. Chris chose (2026-12-09) `straight_on_primal` as the primary
TRiSK mapping, since the mass flux, a twisted (n−1)-form, then takes its
no-flux condition directly as data on the extended dual boundary; both
mappings are kept and compared, because TRiSK with boundaries is not a
settled scheme in the literature. G.2 is therefore the primary closure and
G.1 the alternative.

Related literature (found 2026-12-09):

- Ketefian and Jacobson (2009, JCP 228, "A mass, energy, vorticity, and
  potential enstrophy conserving lateral fluid–land boundary scheme for the
  shallow water equations"): AL81 on a C-grid with stair-step land, walls
  through the normal-velocity points, prognostic flux-form vorticity at
  boundary vorticity points over the fluid quarters of their control
  volumes, boundary depth from constraints. Conserves mass, energy, total
  vorticity and potential enstrophy, and requires a uniform q to stay
  uniform. This is the G.1 layout and closure in finite-volume form; a
  2011 follow-up (JCP) uses piecewise linear boundaries.
- Bauer and Cotter (2018, JCP, arXiv:1801.00691): compatible finite
  elements with slip boundaries; the boundary-vanishing PV space gives
  boundary enstrophy sources, fixed by prognostic boundary vorticity
  variables. Conserves energy, enstrophy and total PV.
- Salmon (2009, J. Mar. Res. 67): square-mesh energy and potential
  enstrophy scheme with walls (boundary weights 1/2, 1/4); mass,
  circulation and potential enstrophy exact, energy to 0.04%; notes that
  Poisson brackets with boundaries are "problematic".
- No published treatment was found of the G.2 layout (walls through mass
  points, no flux on the extended dual boundary) with all three
  properties, nor of a Kelvin wall rule in Q.

### G.1 Mapping I (`twisted_on_primal`)

- **No flux** is essential: the half dual edges crossing the walls are
  constrained dofs of u with value 0 (`EssentialCondition` on the wall
  edges). With a diagonal star this makes the wall flux zero.
- **R** maps each primal cell onto its four sub-cells, including the half
  and quarter dual cells at walls and corners.
- **W** from R as in F.2 with the wall flux columns dropped (wall fluxes
  are zero), rows kept on the wall-crossing half edges (they feed `B_w`),
  zero rows on the extended boundary dual edges (the trace rule:
  `tr(Ĩ ∧ F̃) = tr Ĩ ∧ tr F̃ = 0`).
- **Vorticity** on the half and quarter dual cells includes the wall
  tangential circulation `u_b`: the velocity form's natural data on the
  extended boundary dual edges (where `set_boundary_values` writes).
- **Wall Bernoulli values** `B_w` at the wall-edge midpoints (B's natural
  data) are the multipliers of the no-flux constraint:
  `B_w = B_cell − σ (Q F̃)_wall-edge`, local and explicit.
- **Boundary circulation** evolves by `∂u_b/∂t = −d_∂ B_w`
  (`BoundaryExteriorDerivative` of B's boundary form), the discrete
  Kelvin theorem on each wall: `Σ u_b` is constant because `d_∂` sums to
  zero around a closed wall loop.

A helper `TriskWallClosure` computes `B_w` and `∂u_b/∂t` from (Q F̃, B);
the example uses it. Holding `u_b = 0` instead (MPAS-style masking) keeps
energy and conserves total relative circulation trivially but breaks PV
compatibility next to walls (K.2).

### G.2 Mapping II (`straight_on_primal`)

- **No flux** is natural: zero flux on the extended boundary dual edges
  (default ghost data).
- **R, W** from F.1 and F.2 on the half and quarter dual cells, all edges
  dynamic, W antisymmetric on the full edge set.
- **Boundary q**: q̃ is a twisted 0-form, so its natural data live on the
  extended boundary dual vertices (wall-edge midpoints), like the wall
  flux. They are set once from the initial condition and held fixed.
- **Q** with a Kelvin wall rule (C.6): pairs with exactly one wall edge
  use q of the other (interior) edge; pairs of wall edges use
  - `QWallRule::BoundaryData` (proposed default): the boundary q values,
    which must be one constant per wall loop for exact total circulation
    (checked when Q is built; varying values are allowed with a
    documented circulation drift, K.3);
  - `QWallRule::LoopMean`: the mean of the current q over the wall loop
    (exact for any data, non-local along each wall);
  - `QWallRule::Plain`: Q^TE everywhere (total circulation not conserved).
  All three keep antisymmetry and `Q(1) = W` (with boundary q = 1 when
  q ≡ 1).
- **Grid mapping docs**: `grid_mapping.hpp` and the structured-grids page
  call `twisted_on_primal()` "the TRiSK convention"; that wording changes
  to describe both TRiSK layouts (walls through mass points vs walls
  through normal-velocity points).

### G.3 Hodge stars

Mapping I needs the wall flux `(⋆u)` to vanish when `u = 0` on wall
edges, which holds for the diagonal star. Stars whose wall rows couple to
interior edges (high order, Galerkin, metric-averaged) would need the
no-flux condition on `⋆u` instead (K.5). Mapping II has no such issue.

### G.4 Open boundaries (study)

Added 2026-12-10 at Chris's request: at open boundaries (inflow, outflow,
radiation conditions) can the scheme still have the three properties, with
conservation replaced by exact balance laws, so that mass, energy and
total circulation change only by boundary fluxes, and q̃ ≡ 1 stays 1?

Continuous budgets to reproduce, for a closed boundary loop:
`d/dt ∫ h = −∮ F·n`, `dE/dt = −∮ B F·n` (the PV flux does no work,
`q F^⊥ · F = 0`), `d/dt ∫ q h = d/dt ∮ u·t = −∮ q F·n` (`∮ dB = 0`; on
an open segment between walls the end values of B enter). PV
compatibility: uniform q stays uniform when the inflowing q equals it.

What the operators already give, and what to work out (expectations from
the structure, to be verified):

- **Mass**: exact with boundary flux in both mappings. Mapping II: the
  open-boundary flux is natural data of F̃ on the extended dual boundary
  (as the wall flux is, but time-dependent), and the dual d̃ satisfies
  Stokes with boundary terms. Mapping I: the half edges crossing an open
  boundary stop being constrained to zero.
- **Energy**: summation by parts with boundary data gives the boundary
  pairing `−<tr B, F̃_b>_∂`. Q is antisymmetric on the full edge set, so
  on the interior edges `<F̃, Q F̃>` leaves the boundary-edge rows
  `−Σ_b F̃_b (Q F̃)_b`. Either they join the energy flux through a
  modified boundary Bernoulli value (the `B_w` of G.1 generalised), or
  the PV flux is dropped on open-boundary edges (a consistency cost).
  The study decides which, and whether the result is exactly
  `dE/dt = −<B*, F̃_b>_∂` with a consistent `B*`.
- **Total circulation**: the boundary q of G.2 becomes inflow data where
  `F̃_b` enters and an upwinded interior value where it leaves (a
  generalisation of `QWallRule::BoundaryData`); the Kelvin wall rule
  should then give `d/dt Σ η = −Σ_b q_b F̃_b` exactly (plus the end-point
  B terms on open segments). To check with the wall-wall pairs where an
  open segment meets a wall.
- **PV compatibility**: `Q(1) = W` must keep holding with the boundary
  rows, which needs boundary q = 1 when q ≡ 1 (inflow data 1, outflow
  value from the interior): expected for both mappings.
- **Mapping I**: the essential `u = 0` on wall-crossing half edges is
  replaced by data or a radiation condition; `u_b` and `B_w` become
  boundary data and outputs.
- **Which conditions**: characteristic and Flather-type conditions on
  the normal flux and depth, chosen so that the boundary energy flux of
  the linearised problem is bounded by the data (energy stability).
  The depth upwinding of F.4 takes ĥ from the inflow data on open edges.

Literature to start from: port-Hamiltonian systems, whose Stokes-Dirac
structures are exactly "conservation up to boundary ports" (Seslija, van
der Schaft and Scherpen, J. Geom. Phys. 2012, arXiv:1111.6403, a DEC
discretization; "Port-Hamiltonian systems on discrete manifolds",
arXiv:1201.5764); energy-stable open boundary conditions for the shallow
water equations (Ghader and Nordström, Dyn. Atmos. Oceans 2014;
Nordström, arXiv:2511.04197, boundary flux functions with provable
bounds for nonlinear problems with open boundaries); characteristic
open boundaries in ocean models (Blayo and Debreu, Ocean Modelling
2005; Flather 1976).

Deliverable: an extension of the study prototype (`trisk2d.py`) with
open edges (a channel with inflow and outflow; a Kelvin wave leaving the
domain), the budgets above measured to round-off for both mappings, then
a recommendation: the boundary data of F̃, q̃ and B on an open
`BoundaryRegion`, the closure helpers, and the conditions to offer.

Results (step 5): `tools/studies/trisk-open-boundaries/FINDINGS.md`; all
four balance laws hold exactly in both mappings, with explicit boundary
weights of W, and the Flather-type radiation conditions are energy
stable (summary in J.3 under step 5). In the library: open faces with
`twisted_on_primal` (`TriskW::create(T1, w, open)`, `TriskQOptions::open`,
`TriskWallClosure::create(S1, star, open)` with
`set_radiation_bernoulli` and the open `wall_circulation_tendency`;
`tests/test_trisk_open.cpp`), and open faces with `straight_on_primal`
(slot fluxes as natural data of F̃ read by W and Q, `TriskOpenBoundary`
with B*, inflow PV and radiation; `TriskOpenStraight` tests).

## H. Kinetic energy and the Hollingsworth instability

### H.1 The problem

In the vector-invariant form the derivatives of u in `∇K` and `q × F`
cancel analytically; with C-grid kinetic energies they do not cancel
discretely, which produces near-grid-scale growth for small equivalent
depths (Hollingsworth, Kållberg, Renner and Burridge 1983, "HKRB").
Eldred and Bauer locate the control in Phi (with Q, ⋆ and I). Bell,
Peixoto and Thuburn (2017, QJRMS 143) show that energy-enstrophy
conserving C-grid schemes are linearly unstable with height-coordinate
(non depth-weighted) vorticity fluxes and stable with HKRB's modified
kinetic energy (Hermitian stability matrix), and Peixoto, Thuburn and
Bell (2017) test the hexagonal versions: Gassmann's blended kinetic
energy slows the growth but does not remove it, and more accurate kinetic
energy alone does not fix it.

### H.2 Modified Phi in this framework

Write the kinetic energy of twisted cell c as a quadratic form,
`K̃_c = ½ uᵀ M_c u` with `M_c` symmetric. The current Phi has `M_c`
diagonal (`Phi_{c,e} ⋆_e`). Each modified Phi below only changes the
`M_c`, and the Hamiltonian route keeps energy conservation exact:
`F̃ = δH/δu = Σ_c (h_c/|c|) M_c u` (a depth-weighted symmetric matrix
times u, no longer diagonal). The conditions:

- `M_c` symmetric positive semidefinite (K ≥ 0);
- `Σ_c M_c = ⋆₁` (diagonal or the chosen star), so that with constant
  depth the kinetic energy is `½<u, ⋆u>` and the linearized equations
  about rest are unchanged;
- constants preserved: a uniform flow gives `K = ½|u|²` in every cell.

Variants to implement:

- `Phi::Blended(alpha)` (Gassmann 2013; MPAS uses the same idea):
  `K = α K_cell + (1−α) Rᵀ K_vertex`, where `K_vertex` is the kinetic
  energy of the S 2-cells (built from the edges around each vertex, a
  straight × twisted product on the other complex pairing) remapped to
  the twisted cells with Rᵀ. Default α = 3/4 (Gassmann's; MPAS 0.625).
- `Phi::Hollingsworth` (HKRB 1983, rectangular C-grids): adds cross
  terms between parallel edges two cells apart. In the form used by NEMO
  (`dynkeg`, Hollingsworth option; to be checked against HKRB and Bell et
  al. before coding, K.7):
  `K_{i,j} = (1/48)[8(u_{i−½}² + u_{i+½}²) + (u_{i−½,j−1} + u_{i−½,j+1})² +
  (u_{i+½,j−1} + u_{i+½,j+1})² + (same for v)]`, i.e. 2/3 of the usual
  cell kinetic energy plus 1/3 of the kinetic energy of the transversely
  averaged velocities. Its `M_c` are symmetric PSD and sum to the diagonal
  star on uniform grids; on stretched or mapped grids the weights are
  scaled by the star entries so that the sum rule holds.
- `Phi::Custom`: user-supplied per-cell `M_c` stencils (checked for
  symmetry and the sum rule when built).

### H.3 How the plan tests it

A linear stability study in the style of Bell et al. (2017): linearize the
f-plane shallow water tendencies about a uniform flow at small
equivalent depth (assembled Jacobian through the composed layer), compute
the eigenvalues (SLEPc is in the PETSc cache for downstream codes; the
test uses dense LAPACK on a small grid), and check that the growth rates
of the combinatorial Phi with a non depth-weighted Q are positive and
those of `Hollingsworth` are zero to round-off; report `Blended` in the
docs. Energy conservation is checked for every variant.

## I. Implementation

### I.1 Scheme interface

- `WedgeScheme` gains `exact_frobenius()` (F with the domain pairing on
  periodic grids) and a `BoundaryValues` policy (`Trace`, the default, or
  `None`, today's behaviour for the cup on the dual complex).
- New schemes: `AdjointCup` (straight × twisted and twisted × straight;
  options: the base `CupProduct::Variant`) and `WhitneyCup` (twisted ×
  twisted). `supports` checks orientations; `Wedge::create` stops throwing
  for these combinations and uses `product_orientation()` for the result.
- `AGENTS.md`'s sentence about wedge products with twisted forms is
  updated in the pull request that lifts the error.

### I.2 Kernels

Both new schemes produce `CupRow`s of `CupTerm`s from closed-form
per-axis tables (`src/stag/cup.cpp` gains `make_adjoint_cup_kernel` and
`make_whitney_cup_kernel`), so `CupKernel::apply`, COO assembly of
`fix_left`/`fix_right` and the matrix-free transpose are reused unchanged.
Offsets: a twisted k-form on the T host reads its neighbours across one
cell, so the stencil width stays 1. Terms per output stratum (3D worst
case, 1∧1 → 2): about 8 axis combinations × 8 = 64, comparable to the
symmetrized cup.

Boundary values (I.1 `Trace`): after the interior apply, the result's
ghost layer on extended cells is filled by the same kernel built on the
boundary spaces (`BoundaryFormSpace`, one dimension down) from the traces
of the arguments, then `copy_boundary_values_from`. The assembled
`fix_left`/`fix_right` matrices hold only the interior part, with the
boundary part available through `boundary_lift`, matching how affine
operators already work.

### I.3 TRiSK operators

`include/declib/operators/trisk.hpp`, `src/stag/trisk.cpp`:

- `TriskR`, `TriskW` (`LinearOperator`s, with `Ropt {Combinatorial,
  Metric}`), `TriskQ` (`BilinearOperator`, `QScheme {EnergyConserving,
  Accurate}`, `QWallRule {Kelvin, Plain}`), `KineticEnergy`
  (`NonlinearOperator`, `PhiScheme {Combinatorial, Metric, Blended,
  Hollingsworth, Custom}`), `MassFlux` (`BilinearOperator`),
  `TriskPotentialVorticity` (function), `TriskWallClosure` (mapping I),
  `MassFluxRatio` (frozen diagonal operator of F.4, taking a
  `Reconstruction`).
- W assembled on the host per twisted cell from R (closed form F.2), COO
  into `MATAIJKOKKOS`, applied as a stencil kernel; sub-cell measures for
  metric R from the geometry's existing measure readers.
- Every operator joins `tests/test_contract.cpp` (action, transpose,
  assembly, Jacobian and Jacobian transpose where nonlinear).

### I.4 Python

Mirrors in `python/declib/` (`WhitneyCup`, `AdjointCup`, the TRiSK
classes and enums), NumPy-style docstrings with `:cpp:class:` links.

## J. Tests, documentation and order of work

### J.1 Tests

- Products (1D–3D, both mappings, both orientations of the host, periodic
  and bounded, rectilinear and mapped): Leibniz to round-off including
  cells next to walls (with the trace values); graded commutativity
  (`WhitneyCup`); Frobenius with the domain pairing, and with the boundary
  pairing term when natural data are nonzero; `Ĩ ∧` is a cochain map with
  ±self-adjoint pairing adjoint; convergence rates (second order, max
  norm) for every degree pair.
- TRiSK: `S_D2 W = R T_D2` and `W = −W^T` on the dynamic edges, W
  against the closed form, `R` columns sum to 1, `Ĩ ∧_Whitney = W, R` for
  `Combinatorial`; shallow water tendencies: `dE/dt = 0`,
  `d/dt Σ η = 0`, `η_t = R h̃_t` when Q = W, for both mappings and both
  wall closures, on box and channel grids, rectilinear and mapped.
- Upwinded mass flux: `dE/dt = 0` to round-off for every reconstruction
  (periodic and bounded, both mappings); mass and periodic circulation
  exact; `r = 1` for `Centered` with the `Combinatorial` Phi; the PV
  defect and its order measured; contract tests of `MassFluxRatio`.
- Hollingsworth: H.3.
- Contract tests for every new operator; parallel on 1, 2, 4 ranks with
  at least 4 cells per axis per rank.

### J.2 Documentation

- `products.rst`: new sections "Straight and twisted products"
  (definitions, the identities, the wall rule, rates) and "TRiSK
  operators" (R, W, Q, Phi, the two wall closures, the Hollingsworth
  variants, a shallow water snippet in C++ and Python).
- `boundary-conditions.rst`: trace values of products; the TRiSK wall
  closures.
- Diagrams in `make_figures.py`: the TRiSK stencil with W weights on a
  cell, R on half/quarter cells, the wall closure of mapping I (u_b, B_w).
- `README.md` status list, `TODO.md`, `docs/developer/testing.rst`,
  `AGENTS.md` (twisted wedge sentence).

### J.3 Steps (each its own pull request, on Chris's go)

1. Scheme interface, trace boundary values for `CupProduct` on the dual
   complex, `AdjointCup` with tests and docs.
2. `WhitneyCup` with tests and docs (including the `Ĩ ∧` cochain map).
3. TRiSK R, W, Q (`EnergyConserving`, `Accurate`, centred, APVM and
   WENO edge q), PV helper, `Combinatorial`
   and `Metric` Phi with `KineticEnergy` and `MassFlux`, the upwinded
   mass flux (`MassFluxRatio`), both wall closures, the shallow water
   example.
4. Hollingsworth kinetic energies (`Blended`, `Hollingsworth`, `Custom`)
   and the linear stability test.
5. Open boundaries (G.4): the study first, then the boundary data and
   closures it recommends. (Done; this file is kept as the record of the
   plan.)

## K. Open questions, with suggested defaults

*Chris approved the plan on 2026-12-10 ("The plan looks good now"): the
suggested defaults below stand where no decision is recorded.*

*Step 1 findings (see `TODO.md`): trace values make Leibniz exact at walls,
box edges included once the codimension-two and -three extended cells get
values consistent with the measure split of merged boundary cells (filled
when boundary data are set); `AdjointCup` wall rows are first order with
`straight_on_primal` and not consistent in general with
`twisted_on_primal` (kept, since exact Frobenius fixes them; Chris,
2026-12-10), and the plain variant throws on grids with walls; boundary data now reach periodic and parallel ghost
copies (they did not before).*

*Step 2 findings: `WhitneyCup` has exact Leibniz (both mappings, every
layout, box edges included), graded commutativity and Frobenius (with
`straight_on_primal`: when only the middle argument has boundary data), and
`1~ ∧` is a cochain map with the R and C-grid weights; second order on
periodic grids and with `twisted_on_primal` walls. With
`straight_on_primal` its wall rows are not consistent (half dual cells
count as whole cubes: `1~ ∧ x~` gives 3/4 of a constant 2-form next to a
wall); see `TODO.md`. The trace values of `twisted_on_primal` results take
the face analogue of the pairing sign times (-1)^((k+l)(m-1)).*

*Step 3 is split into three pull requests (Chris, 2026-12-10): 3a R, W,
Phi, `KineticEnergy`, `MassFlux` and the PV helper; 3b Q (wall rules,
centred, APVM and WENO edge q); 3c the upwinded mass flux, the
`twisted_on_primal` wall closure and the shallow water example.*

*Step 3a findings: W is built cell by cell with the Thuburn rule (the
`1/2` is the share of the flux through an edge that the neighbouring
twisted cell takes back); treating the straight cells outside the domain
as corners of zero R weight keeps PV compatibility and antisymmetry exact
on the half and quarter cells of `straight_on_primal` and on the half dual
cells of `twisted_on_primal` (rows on the wall-crossing dual edges kept,
wall flux columns dropped), on every wall layout and on mapped grids, so
no global solve is needed. Combinatorial R and W equal `1~ ∧` of
`WhitneyCup` with `twisted_on_primal` on bounded grids too. All metric
weights come from the kites (mapped: 6×6 Gauss points of det J on the
reference sub-box). The mass flux for a non-diagonal star is
`½(h_e ⊙ ⋆u + S ⋆ᵀ S (h_e ⊙ u))`; the energy identity holds to round-off
with the diagonal and Galerkin stars (to the Krylov tolerance of the
dual-hosted Galerkin star).*

*Step 3b findings: Q is built on the entries of W (one COO pattern, values
reset per q). The Kelvin rule keeps total circulation for both QScheme
values, since only the wall rows enter it and each interior column's wall
rows sum to zero. APVM: `v_e = ±(W⋆u)_e/|e|`, the sign the product of
`complement_sign` (the star) and the side of the rotation (opposite for the
two mappings), checked on uniform flows; at a wall vertex
(`straight_on_primal`) q is the mean of the boundary data of the wall edges
there, which makes the along-edge difference exact for linear q (the mean
of the cells around it would be off by half a cell). TriskQ stays a
`BilinearOperator` in (q, F) with the velocity held by reference (as the
carrier of `MixingRatio`); `velocity_derivative()` is the exact APVM
derivative in u, not wired into composed Jacobians (TODO.md). WENO edge
values use a standalone Jiang-Shu WENO3/5 (TODO.md); measured edge-value
rates 2.0 (WENO3, max norm, extrema) and 4.7-5.3 (WENO5).*

*Step 3c findings: `MassFluxRatio(h, F)` is one diagonal operator frozen at
the state; `pairing_adjoint()` gives the same r on straight 1-forms, so the
energy is exact for every reconstruction (checked at round-off with every
wall rule and both mappings). r = 1 on edges whose stencil reaches a
wall-cut cell or leaves the domain, which includes every edge next to a
wall, so total circulation stays exact for every reconstruction too (the
F.4 note that the wall Kelvin rules break with r ≠ 1 does not apply);
only PV compatibility is lost. r − 1 converges at 1.00 (upwind) and 1.98-1.99
(WENO3/5), limited by the centred h_e. The G.1 closure works as planned:
`B_w = −(QF + dB|_{B_w=0})_e / σ_e` on each wall-crossing edge (σ_e the
coefficient of the wall value in dB, read once by applying d to unit wall
values), `∂u_b/∂t = −d_∂ B_w`; energy, total circulation and
`d u_t = R h_t` on half and quarter cells hold at round-off, and dropping
B_w breaks the last two. K.5: `TriskWallClosure::create(velocity, star)`
throws for a non-diagonal star. Example: RK4 over 100 steps (16², geostrophic
adjustment) keeps energy to 1.6e-9, mass and circulation to round-off
(8e-7 circulation drift with `QWallRule::Plain`), q = 1 to 4e-15. Not
done (TODO.md): the Kelvin-wave and geostrophic-basin reference runs and
the steepening-wave comparison of F.5; the depth reconstruction is
standalone (no TENO, limiters, FaceBound).*

*Step 4 findings (`tools/studies/trisk-hollingsworth/`): the HKRB formula
of H.2 is NEMO's `dynkeg` form, `K = 2/3 K(u) + 1/3 K(ū)` with ū the
average of the parallel edges one row away across the flow. It does NOT
satisfy the sum rule `Σ_c M_c = ⋆` of H.2: on a uniform grid its total is
`(1 − β + β cos² kΔ) ½<u, ⋆u>` for a transverse mode, so it is a different
energy norm (still exact energy conservation through its own mass flux).
Built as sums of energies of mapped velocities, `K = Σ w_k K_0(A_k u)`
with `F = Σ w_k A_k^† F_0(h, A_k u)` (exact derivative for any maps), not as
per-cell `M_c`: `Hollingsworth` is {1 − β, I}, {β, A_H} with
`A_H = σ^{-1/2} A_0 σ^{1/2}` (σ the diagonal star), and `Custom` takes user
terms (w_k, A_k) instead of per-cell `M_c` stencils (a deviation from H.2:
symmetric PSD is automatic, the sum rule is not checked). `Blended` is a
diagonal Phi (α Phi_comb + (1 − α) R̂ Ψ, kites for R̂), so TriskPhi and the
sum rule keep working. Linear stability (H.3) of the height-coordinate
equations about a uniform flow, energy-conserving Q: Combinatorial grows
(0.22 U/Δx at c/U = 0.1, fΔx/U = 0.5), HKRB's β = 1/3 only slows it
(0.093), Blended 0.75 / 0.625 too (0.13 / 0.069). β = 1/4 is neutrally
stable (< 1e-13 for every c/U, f and flow angle tried, both mappings):
TriskQ's energy-conserving coefficients average q across the flow with
symbol `3/4 + 1/4 cos kΔ`, and K must apply the same smoothing to cancel
`dK` against the vorticity term (HKRB's 1/3 matches EEN instead). So
`PhiOptions::cross_weight` defaults to 1/4 (Chris to confirm; 1/3 is the
HKRB option). With `QScheme::Accurate` the cell energy is already stable
and every modified energy destabilizes. Without rotation every energy is
neutral; the depth-weighted shallow water equations are stable with every
energy (energy conservation). Using the plain flux in the Coriolis term
(only K modified, as NEMO) leaves β = 1/4 unstable (7e-3): the modified
mass flux is part of the cure. Not done (TODO.md): the stability of β = 1/4
on stretched and mapped grids and next to walls.*

*Step 5 study findings (`tools/studies/trisk-open-boundaries/`, see its
`FINDINGS.md`): the balance laws are exact in both mappings (mass, energy,
total circulation and q ≡ 1 to round-off, combinatorial and metric R,
uniform, stretched and off-centre grids, channels, open corners, all
sides open). Mapping II: one boundary flux slot per (boundary vertex, open
side) as natural data of F̃; W gets the explicit weights
`W[e, slot(v)] = P2[c(e), e] R[c(e), v]` (unique; interior W unchanged);
`dE/dt = −Σ B*_b F̃_b` with `B*_b = B_v + q_b Σ_e W_eb F̃_e`, so the
modified boundary Bernoulli value of G.4 is the exact option. Mapping I:
`B_w` at open midpoints is the port data, W gets `±1/2` rows on the
boundary dual edges b(v) for the open edges at v and corner entries
`±(1/2 − R[c, v])` on closed-wall rows (unique; interior W unchanged);
closed rows that skip the corner columns make W inconsistent. The
Flather-type conditions `F̃_b = λ (B* − B_ext)` (II) and
`B_w = B_ext + F_out / λ` (I), `λ = L c / g`, give
`d/dt (E − B_ext M) ≤ 0` exactly; a Kelvin wave leaves a channel with
3e-5 to 8e-5 of its energy left at 32 cells per unit length, and an
oblique hump reflects 6e-4 (I) / 2e-3 (II) of its energy at 20. The exact
mapping II weights are a family `W + t d(δ_v)` per slot; only the local
member (t = 0) is consistent (first order on a steady geostrophic channel
flow; a Thuburn-rule spoke extension, |t| = 1/2, is O(1) off). Found on
the way: next to walls, mapping II is O(1) inconsistent for a depth gradient
normal to the wall (half dual cells; closed channels too), in TODO.md.*

1. **Mappings for TRiSK.** *Decided by Chris (2026-12-09): both mappings,
   with `straight_on_primal` primary (no flux as data on the extended dual
   boundary); the two wall closures are compared, since TRiSK with
   boundaries is not settled in the literature.*
2. **Mapping I wall circulation.** Advance `u_b` by `−d_∂ B_w` (Kelvin;
   all three properties) or hold it at zero (MPAS-style; PV compatibility
   lost next to walls)? *Default: advance it; `u_b = 0` as an option.*
3. **Mapping II Q wall rule.** For wall–wall pairs: boundary q data
   (Chris's suggestion; local, exact Kelvin only if constant along each
   wall loop), the per-loop mean of q (exact always, non-local), or plain
   Q^TE (no Kelvin)? When the boundary q data vary along a wall: allow
   with the drift documented, or `TypeError`? *Default: `BoundaryData`
   as the default rule, varying data allowed and documented,
   `LoopMean` and `Plain` as options.*
4. **Base cup of `AdjointCup`.** `Symmetrized` (graded self-adjoint,
   second order) or `Plain` (associative, first order in mixed degrees)?
   *Default: `Symmetrized`, both offered.*
5. **Non-diagonal stars with mapping I walls.** `TypeError` for stars
   whose wall rows touch interior edges, or impose no flux on `⋆u`
   (a constraint across several u dofs)? *Default: `TypeError` for now,
   the constraint in `TODO.md`.*
6. **Q variants.** `EnergyConserving` and `Accurate` now; potential
   enstrophy (Q^PE) and doubly conserving (Q^DBL, coefficients fixed by
   R) later? *Default: yes, PE and DBL in `TODO.md`.*
7. **Hollingsworth kinetic energy.** Implement `Blended(α)` (default
   α = 3/4) and the HKRB cross-term form (formula to be checked against
   HKRB 1983 and Bell et al. 2017), plus `Custom`? Which should be the
   default Phi? *Default: all three; default Phi stays `Combinatorial`
   (Hollingsworth variants opt in).*
8. **Names.** `WhitneyCup`, `AdjointCup`; TRiSK classes `TriskR`,
   `TriskW`, `TriskQ`, `KineticEnergy`, `MassFlux` in `trisk.hpp`?
   *Default: as written.*
9. **Trace values for the existing cup.** Give `CupProduct` results on
   the dual complex trace values on extended cells (changes today's
   results only in the ghost layer, makes its Leibniz rule exact at
   walls)? *Default: yes, behind the `BoundaryValues` policy with `Trace`
   default.*
10. **R default.** `Metric` (equal to `Combinatorial` wherever dual
    vertices sit at cell midpoints) or `Combinatorial` (= `Ĩ ∧_Whitney`)?
    *Default: `Metric`.*
11. **Dimensions.** `AdjointCup` and `WhitneyCup` in 1D–3D; TRiSK
    operators 2D only (layered and 3D use later)? *Default: yes.*
12. **Mixed Whitney family.** A Galerkin straight × straight and
    straight × twisted family from `∫ W_S(a) ∧ W_S(b) ∧ W_T(c̃)` (needs
    integrals over the S/T common refinement in reference coordinates) is
    possible but not planned. *Default: note in `TODO.md` only.*
13. **Frobenius at walls with natural data.** Accept and document the
    boundary pairing term (exact identity with `BoundaryTopologicalPairing`)
    rather than changing the products at walls? *Default: accept and
    document.*
14. **APVM time scale.** *Decided by Chris (2026-12-09): the
    scale-invariant τ = c |e| / |u_e| only; `Centered` stays the default
    edge reconstruction.*
15. **WENO edge q.** *Decided by Chris (2026-12-09): q as a cell
    quantity with the usual 1D WENO face reconstruction across the edge,
    upwinded by the velocity across it (the WENO version of `Centered`).*
16. **Upwinded mass flux (F.4).** Off by default (`Centered`), with the
    loss of PV compatibility and of wall Kelvin documented when it is on;
    first-order upwind allowed (PV noise documented); the Hollingsworth
    variants use their diagonal edge depth in r; built in step 3 with Phi
    and the mass flux. *Default: as written (added 2026-12-10).*
17. **Open boundaries (G.4).** Study first and implement in step 5 only
    if the balance laws come out exact (otherwise record the findings in
    `TODO.md`)? Which conditions first: prescribed inflow flux and depth,
    and a Flather-type radiation condition at outflow? *Default: yes to
    both (added 2026-12-10).*
