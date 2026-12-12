# Open boundaries for the TRiSK shallow water scheme

Study of plan section G.4 (`plans/TODO-trisk-cup-products.md`). The question
is whether the three TRiSK properties survive at open boundaries when
conservation is replaced by balance laws. That means mass, energy and total
circulation change only by boundary fluxes, and q ≡ 1 stays 1 when the
inflowing q is 1.

```
python tools/studies/trisk-open-boundaries/open2d.py          # identities
python tools/studies/trisk-open-boundaries/open2d.py kelvin   # radiation runs
python tools/studies/trisk-open-boundaries/consistency.py      # steady channel flow
```

Needs numpy and scipy. Outputs are in `results/identities.txt` and
`results/kelvin.txt` and `results/consistency.txt`. `complex2d.py` is the 2D primal and extended dual
complex of the earlier TRiSK study. It is copied here unchanged so the
scripts run from the repository.

## Setup

The grids are 2D tensor-product grids. Any subset of the four sides is open
and the rest are walls. W is solved from PV compatibility `S_D2 W = R T_D2`
(the divergence includes the boundary fluxes) on a fixed sparsity pattern,
with antisymmetry on interior pairs. The study checks every combination of:

- R: combinatorial or metric;
- grids: uniform, stretched, or off-centre duals (`theta = 0.5`);
- open sides: a channel open left and right, a box open on the right, a box
  open at the bottom and right (an open corner), or all sides open.

All runs use a 6 × 5 grid. The tendencies use the energy-conserving Q on
W's entries, with the Kelvin wall rule of G.2.

## Mapping II (`straight_on_primal`: h on dual cells, F on dual edges)

**Boundary data.** The outward flux `F_b` through the boundary half edges of
each boundary dual cell is natural data of the twisted 1-form F. There is
one slot per (boundary vertex, open side). An open corner has two slots,
which is exactly what the DMStag ghost layer stores. The boundary PV `q_b`
is inflow data where `F_b < 0`. Where the flux leaves, it is the mean q of
the cells around the vertex.

**W.** W gains one column per slot. Under the local rule, a slot couples
only to the boundary edges of its own side at its vertex. The solution is
then **unique** (nullity 0) and explicit:

    W[e, slot(v, side)] = P2[c(e), e] · R[c(e), v]      (c(e) the cell of boundary edge e)

This is the Thuburn rule with the slot as one more edge of the boundary
cell. Every interior weight is unchanged from the closed box (to 3e-15).
If the slot may couple to every edge at v (the "wide" rule), W is not
unique: the nullity is 6 to 26, one `d(δ_v)` per slot, and only the local
member is consistent (see "Consistency" below).

**Budgets.** All hold exactly (relative residuals ≤ 3e-15, every case):

    d/dt Σ h   = −Σ F_b
    dE/dt      = −Σ B*_b F_b,       B*_b = B_v + q_b Σ_e W_{e,b} F_e
    d/dt Σ η   = −Σ q_b F_b
    q ≡ 1, inflow q_b = 1  ⇒  dη/dt = R dh/dt

Q is antisymmetric, so the boundary columns' PV flux does work on the
interior flux, and that work joins the energy flux through the modified
Bernoulli value `B*`. Of the two options in G.4, the "modified boundary
Bernoulli value" option is the one that comes out exact. The correction
`q_b Σ W F` is O(Δx · U · q · h) next to `B_v`.

## Mapping I (`twisted_on_primal`: h on primal cells, F on primal edges)

**Boundary data.** The half dual edges that cross the open edges carry a
prognostic u. On those edges, the Bernoulli value `B_w` at the midpoint of
the open edge is **data**: it is the port variable. On closed walls, `B_w`
stays the multiplier that keeps u = 0 (`TriskWallClosure`). The tangential
circulation `u_b` on the extended boundary dual edges stays prognostic.
`q_w` follows the same rule as `q_b` (inflow data, or the edge's interior
value).

**W.** W gains columns for the open edges and rows on the boundary dual
edges b(v). The local rule that works is:

- b(v) rows read only the open edges at v;
- closed-wall rows read the open columns of the cell they share (corner
  cells);
- an open column is the antisymmetric partner of the existing wall row,
  `W[i, w] = −W[w, i]`.

The solution is then **unique** and explicit:

    W[b(v), w] = ±1/2                       (w an open edge at v; the sign is the orientation)
    W[closed w', open w] = ±(1/2 − R[c, v]) (corner cell c, v the corner vertex)

Every interior weight is unchanged from the closed box. If the closed-wall
rows may not read open columns, the system has no solution: the W
residual is 0.15 and the circulation and q = 1 errors are about 0.1 (except
when every side is open). Letting b(v) read every open edge of the cells
around v gives an exact but non-unique W (nullity 2 to 4).

**Budgets.** All hold exactly (relative residuals ≤ 1.1e-14, every case):

    d/dt Σ h   = −Σ F_out,w                 (F_out,w = s_w F_w, outward)
    dE/dt      = −Σ B_w F_out,w
    d/dt Σ η   = −Σ q_w F_out,w
    q ≡ 1, inflow q_w = 1  ⇒  dη/dt = R dh/dt

## Radiation (Flather-type) conditions

The conditions use an external rest state, with `B_ext = g H`,
`c = sqrt(g H)` and `λ = L c / g` (L the length of the open piece):

    mapping II   F_b = λ (B*_b − B_ext)
    mapping I    B_w = B_ext + F_out,w / λ

From the exact budgets, the available energy `E_a = E − B_ext M` (+ const)
satisfies

    dE_a/dt = −Σ λ (B* − B_ext)²   (II),    −Σ F_out² / λ   (I)    ≤ 0.

`B*` depends on `F_b` only through the upwind choice of `q_b`. A predictor
`λ (B_v + q_out X − B_ext)` picks the sign, and F_b then uses the same q_b
as Q, so the identity stays exact. In every run, the energy budget holds to
5e-16 at every step, and dE_a/dt is never positive beyond round-off.

**Kelvin wave leaving a channel.** The domain is 2 × 1 with walls at y = 0
and y = 1, open at x = 0 and x = 2, a Rossby radius of 1/4, a = 0.01 H,
and RK4 to t = 3. The numbers are the available energy left at t = 3, as a
fraction of the initial value (closed channel: 1.000, the wave is fully
reflected):

| cells per unit length | mapping II | mapping I |
|---|---|---|
| 16 | 8.5e-4 | 3.8e-4 |
| 32 | 7.6e-5 | 3.3e-5 |

The residual falls by about 11 per refinement. The largest remaining
|η|/a is 3e-3 (II) and 2e-3 (I).

**Gaussian hump in a box open on all sides** (f = 0; oblique incidence and
corners). The reference is a closed 2 × 2 box, compared on the unit box at
t = 1.2, before its wall reflections return. The numbers are the reflected
energy (open minus reference), as a fraction of the initial energy:

| cells per unit length | mapping II | mapping I |
|---|---|---|
| 10 | 1.6e-2 | 4.3e-3 |
| 20 | 2.1e-3 | 6.0e-4 |

## Consistency: a steady geostrophic channel flow

`consistency.py` tests a uniform zonal flow U with geostrophic depth
`h = H − (f U / g)(y − 1/2)`. This is a steady nonlinear solution in a
channel with walls at y = 0 and 1. The channel is open at x = 0 (exact
inflow flux and PV as data) and at x = 2 (exact outflow flux; mapping I:
exact `B_w`). The numbers are max |u_t| per unit length, with f U = 0.2:

| cells | II, away from walls | II, local slots shifted by ±1/2 d(δ_v) | I, away from walls | I, next to walls |
|---|---|---|---|---|
| 8 | 1.7e-4 | 1.0e-1 | 1.7e-5 | 3.3e-4 |
| 16 | 7.8e-5 | 1.0e-1 | 4.6e-6 | 1.7e-4 |
| 32 | 4.1e-5 | 1.0e-1 | 1.2e-6 | 8.6e-5 |

- **The exact weights form a family.** The slot columns of mapping II can
  be shifted by `t d(δ_v)` (`P2 P1 = 0`) without breaking any budget. The
  wide sparsity pattern holds exactly this family, and a Thuburn-rule
  extension (the slot as an ordinary spoke) is a member of it with
  |t| = 1/2. Only the local weights (t = 0) are consistent: they are first
  order at open boundaries. Any shift adds an O(1) error, because it moves
  `q_b t F_b` into the Bernoulli value of the boundary vertex.
- **Mapping I is second order away from the walls**, the same as in a
  periodic channel, so the open boundaries add no error there.
- **Next to walls, mapping II is O(1) inconsistent (0.05 = fU/4), in a
  closed periodic channel just the same.** This is a wall property, not an
  open-boundary one. The depth of a half dual cell at a wall vertex is the
  mean over the half cell, which sits a quarter cell inside the wall. The
  gradient `dB` along the edge leaving the wall therefore sees 3/4 of the
  depth difference. Mapping I has no such error next to walls (first order
  there). Recorded in `TODO.md`.

## Recommendation

The balance laws are exact in both mappings, so plan K.17's default
applies: implement. The pieces:

- **Mapping II.** Open-boundary fluxes become natural data of F on an
  open `BoundaryRegion`, with the local slot weights (not the Thuburn
  rule's spokes, which are O(1) inconsistent). The dual d already handles this, giving the mass
  budget. W gets the explicit slot weights `P2 · R` as its boundary lift.
  TriskQ multiplies those entries by a boundary PV form (inflow data or the
  mean of the cells around the vertex), and a helper returns `B*`.
- **Mapping I.** `TriskWallClosure` generalises to open edges: `B_w` is
  data there, u on the crossing half edges is free, and W gets the
  b(v) = ±1/2 rows and the corner entries.
- **Conditions.** Prescribed inflow flux (II) or Bernoulli value (I) with
  inflow q, and the Flather-type radiation condition above, which is
  energy stable by construction.
- **Not covered.** Open boundaries on mapped grids (the local rule is
  combinatorial, so it should carry over, but this is not measured); the
  upwinded mass flux ratio of F.4 on open edges, which needs ĥ from inflow
  data; Hollingsworth cross averages next to open edges.
