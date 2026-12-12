# Plan: well-balanced WENO reconstructions for the extrusion

This file is a plan, not documentation. It describes what "well balanced"
means for a model built from DecLib++ operators, what to add so that the
WENO (and every other nonlinear) reconstruction of the extrusion keeps
steady states exactly, how that fits the reconstruction framework of
`TODO-extrusion-reconstructions.md`, how it is tested and documented, and
the questions for Chris (section N, each with a suggested default). The
matching items of `TODO.md` are removed or narrowed as steps land; the
file stays in `plans/` as a record when the work is done.

Scope, as requested: add well-balanced WENO to DecLib++. Steps ran one at
a time on Chris's go.

**Status: finished** (2026-12-12). Every step of section M is done: offset
references (#101), ratio references and supplied faces (#112), centered
faces of order 4 and 6 (#114), limiters with a reference (#121), mapped
grids (#124) and limiters on block stencils (step 5b), exact Jacobians and
the one-pass kernel (#127), and the conclusions (step 6b: "Choosing a
reference" in `docs/user-guide/products.rst`, `FINDINGS.md` section 8).
What stays open is in `TODO.md`.

The statements marked "measured" come from three places. The scripts and
their output are in the project files folder, `well-balanced-study/` (not
in the repository):

- `wb1d.py`: two periodic 1D staggered models written the way a DEC model
  is, with Jiang–Shu WENO5 and the domain-mean epsilon of this library;
- `tswe_lp.py`: the three thermal lakes at rest of GEMINA-DEC in its
  collocated Lie–Poisson form, in 1D, with WENO3;
- `lake_lp.cpp`: the same three lakes in 2D with DecLib++'s own operators
  (`approximate_jacobian_left` and its pairing adjoint, frozen at rest),
  centered, WENO3 and WENO5.

GEMINA-DEC's verification report (`tswe-lake-at-rest`) found that none of
its three thermal lakes at rest is kept by WENO3 transport, with errors of
second order. Sections B and C explain each of the three.

Contents

- A. What exists now
- B. What well balanced means for a DEC model
- C. Results of the studies
- D. Reconstructing the deviation from a reference
- E. Reference face values and discrete equilibria
- F. Limiters and bounds with a reference
- G. Linearization, Jacobians and adjoints
- H. Walls, block stencils and mapped grids
- I. Interface
- J. How this fits the reconstruction framework
- K. The study and the tests
- L. Documentation
- M. Order of work
- N. Open questions, with suggested defaults

---

## A. What exists now

- `ExtrusionScheme` reconstructs the densities of `k`-cells at the
  `(k-1)`-cells they sweep, on pencil, block and directional stencils, on
  rectilinear grids and on the reference grid of mapped geometries
  (`include/declib/operators/interior_product.hpp`, `src/stag/interior.*`).
  Steps 1 to 3 of `TODO-extrusion-reconstructions.md` are in: the
  reconstruction framework (`Reconstruction::WENO` and `TENO`,
  `ReconstructionOptions`, `EpsilonScale`, the pencil engine with
  per-cell tables), the mapped, Z, Z+ and central-upwind weights, TENO
  and the sixth-order product on pencils. Its steps 4 to 9 add
  adaptive-order rules, limiters, BVD, block rules and exact Jacobians.
- Every rule gives the weights `lam` of a linear combination of the cells
  it reads, and everything downstream (action, frozen matrix, matrix-free
  transposes, the mixed operator, boundary fluxes of cut cells) sees only
  `lam`.
- The WENO weights are invariant under `alpha -> a alpha + b` (the
  epsilon is a multiple of the domain mean of the squared neighbour
  differences), so constants and multiples are reconstructed exactly.
- `MixingRatio` transports a density `alpha` by the mass flux of a carrier
  `rho`: the face value is `alpha`'s own reconstruction, its ratio to the
  carrier's face value is clipped into `RatioBounds`, and a uniform ratio
  is transported exactly (by the scale invariance). `FaceBound::Positive`
  blends a face value toward the upwind cell so that
  `0 <= a_f <= kappa a_u`.
- `InteriorProduct::approximate_jacobian_left(X, alpha)` is the derivative
  in the vector field with the reconstruction frozen: `X -> i_X alpha`
  with the face values of `alpha` held. Its `pairing_adjoint()` is the
  term a momentum equation needs next to a transport term for energy
  conservation, and it reads the same face values.
- Operators applied to forms with boundary data are affine; matrices hold
  the linear part and `Form::boundary_lift()` gives the rest.
- Models and time stepping live in user libraries. The library has no
  reference state, no notion of an equilibrium, and no test that a rest
  state of a model with gravity or bathymetry stays at rest.
- On mapped geometries a uniform physical density is not uniform in
  reference densities, so it is preserved only to the order of the scheme
  (`TODO-extrusion-reconstructions.md`, F.1, which measures it).
- `TODO-trisk-cup-products.md` (pull request #69) plans the TRiSK shallow
  water operators: its `MassFlux` uses `Phi` (not the extrusion), and its
  `Q` has a WENO edge reconstruction of the potential vorticity.

## B. What well balanced means for a DEC model

### B.1 The balance condition

Take a model with densities `D_i` (twisted `n`-forms: mass or depth,
entropy or buoyancy density, tracers) and the 0-forms
`B_i = delta H / delta D_i` computed from the cell values through a Hodge
star. In the momentum (Lie–Poisson) form GEMINA-DEC uses, and in the
velocity (curl) form,

```
dD_i/dt + d(D_i,f u_f) = 0                          D_i,f = face value of D_i
dm/dt + (advection of m) + sum_i D_i,f dB_i = 0      (momentum form, averaged to the cells)
du/dt + (rotational term) + sum_i s_i dB_i = 0       (velocity form, s_i = D_i,f / rho_f)
```

Energy conservation asks for the same face values in the transport and in
the momentum equation (the second is the pairing adjoint of the first with
the reconstruction frozen). At rest every flux vanishes, and the state is
steady exactly when, on every face,

```
sum_i D_i,f (dB_i)_f = 0.                                              (*)
```

That is the only place a reconstruction enters a rest state. Two things
decide whether (*) holds: the face values, and whether the cell values are
an equilibrium of the discrete model at all.

### B.2 The cells must be a discrete equilibrium

(*) is a condition on cell values through the `B_i` the model computes.
With the diagonal star `B_i` is a function of the cell means, so a lake at
rest needs `⋆h + b` constant with the model's own `b`. The de Rham map
(cell integrals) of a continuous lake, next to `b` sampled at the cell
centres, misses that by `O(h^2)`, for every reconstruction, the centered
one included. Measured with the library on GEMINA-DEC's lake (a) (uniform
buoyancy, `h + b` constant, Gaussian mountain): the residual is 12%, 4.4%
and 1.2% of either term at 16, 32 and 64 cells with centered, WENO3 and
WENO5 alike, and round-off (`1e-14`) with all three when the cells are set
from the centre values, `h = ⋆^{-1}(h0 - b)`. A reconstruction that reads
only the cells cannot repair a state that is not a discrete equilibrium;
the remedies are in section E.

### B.3 What is balanced already

For cells that are a discrete equilibrium, measured (section C):

- **One density** (shallow water with `B = g(⋆h + b) + K`): (*) is
  `dB = 0`, with no reconstruction in it. Every such lake is steady to
  round-off for every rule and any bathymetry, steps included.
  (Collocated finite volume schemes need hydrostatic reconstruction here
  because their dissipation follows the wave speeds; the extrusion upwinds
  by `u`, which vanishes.)
- **Every `dB_i = 0`** (isothermal rest states).
- **Uniform ratios** (isentropic rest states; thermal lakes with uniform
  buoyancy, GEMINA-DEC's lake (a)): the rules reproduce constants and the
  weights are scale invariant, so `S_f = s0 h_f` to round-off (measured in
  the library: `6e-16` with WENO3 and WENO5) and (*) reduces to a
  difference of 0-forms.
- **Uniform products, centered only**: the centered face values obey a
  discrete product rule, `mean(h) dS + mean(S) dh = d(h S)`, which keeps
  GEMINA-DEC's lake (b) (flat bottom, `h^2 s` constant) to round-off.
  Upwind-biased and nonlinear rules lose it.

### B.4 What is not

- **Lakes like (b) with WENO**: residual 4.6e-3, 9.9e-4, 2.1e-4 of the
  term with WENO3 at 16, 32, 64 cells (2.5e-3, 6.8e-4, 1.7e-4 with WENO5),
  against round-off with the centered rule.
- **General stratification**: rest states where a ratio and its conjugate
  `B` both vary (GEMINA-DEC's lake (c), buoyancy following the mountain at
  uniform depth; entropy and temperature in a stratified atmosphere). (*)
  then fixes the face ratio, `s_f = -(dB_rho)_f / (dB_S)_f`, which no
  consistent reconstruction of `s` hits: 2.0e-3 to 2.3e-4 with the
  centered rule, 4.7e-2 to 3.6e-3 with WENO3. An upwind-biased rule also
  flips between its two one-sided values with the sign of a velocity that
  is zero, and its weights respond to the background profile.
- **Perturbations of a rough background**, at rest or not: over stepped
  bathymetry or across an inversion the smoothness indicators see the
  background, so a smooth perturbation is reconstructed at low order.
- **Uniform states on mapped grids** (section A).
- **Moving equilibria** (moving water, geostrophic balance): they involve
  the mass flux, the kinetic energy and the potential vorticity
  reconstruction, not only (*). Not targeted here (N.1).

### B.5 The three properties this plan asks for

For a declared equilibrium, a reconstruction is well balanced if

1. **Exact:** the face values at the equilibrium are the ones (*) needs,
   so the model's residual is zero to round-off;
2. **Single valued:** at the equilibrium the face values do not depend on
   the upwind side or on the nonlinear weights, so a perturbation of size
   `delta` changes the residual by `O(delta)`;
3. **Perturbation accurate:** the nonlinear weights and limiters respond to
   the deviation from the equilibrium only, at the design order of the
   rule.

### B.6 The approaches in the literature, in these terms

- **Reconstructing an equilibrium variable** (`h + b` instead of `h`:
  Audusse, Bouchut, Bristeau, Klein and Perthame, SIAM J. Sci. Comput.
  2004; Kurganov and Petrova, Commun. Math. Sci. 2007; Xing and Shu, JCP
  2005 and 2006; Noelle, Pankratz, Puppo and Natvig, JCP 2006). Here: an
  offset reference `alpha_ref = -b` (section D).
- **Source terms with the weights of the flux** (Xing and Shu, JCP 2005):
  here the pairing adjoint of the frozen reconstruction, which exists.
- **Deviation from a stored equilibrium** (Botta, Klein, Langenberg and
  Lützenkirchen, JCP 2004; Berberich, Chandrashekar and Klingenberg,
  Comput. Fluids 2021; the reference states of atmospheric models): any
  equilibrium, any dimension and grid, no equation of state in the
  scheme. This is the mechanism of section D.
- **Local equilibrium reconstruction** (Käppeli and Mishra, JCP 2014;
  Chandrashekar and Klingenberg, SIAM J. Sci. Comput. 2015; Xing and Shu,
  J. Sci. Comput. 2013 and Li and Xing, JCP 2016 for WENO;
  Grosheintz-Laval and Käppeli, JCP 2019; Klingenberg, Puppo and Semplice,
  SIAM J. Sci. Comput. 2019; Castro and Parés, J. Sci. Comput. 2020): the
  member of an equilibrium family through each cell's data is subtracted.
  It balances a family without a stored state but needs the model's
  equation of state inside the reconstruction (N.2).
- **Discretely well balanced** schemes (Berberich, Käppeli, Chandrashekar
  and Klingenberg, Commun. Comput. Phys. 2021) balance a discrete
  approximation of the equilibrium: section E.
- **Positivity with balance** at wet and dry fronts (Audusse et al. 2004;
  Xing, Zhang and Shu, Adv. Water Resour. 2010): section F.
- **Moving water and geostrophic equilibria** (Noelle, Xing and Shu, JCP
  2007; Chertock, Dudzinski, Kurganov and Lukáčová-Medvid'ová, Numer.
  Math. 2018; Kurganov, Liu and Zeitlin, JCP 2020 for thermal rotating
  shallow water): N.1.

## C. Results of the studies

### C.1 Staggered models in 1D (`wb1d.py`)

Periodic 1D, cells for densities and faces for the velocity, SSP-RK3.
Model A is compressible Euler with a potential in the velocity form of
B.1 (`du/dt + d(K + Phi + g) + s_f dT = 0`, ideal gas, `g` the Gibbs
function); model B is shallow water over bathymetry. Cells are set from
the centre values.

1. Isothermal and isentropic rest states and every one-density lake at
   rest are steady to round-off with plain WENO5 (residuals `1e-13` or
   zero).
2. A rest state with `T` linear in `Phi` (entropy and temperature both
   vary) is not: the residual is 4.2e-4, 1.0e-4, 2.6e-5 at N = 32, 64,
   128. That is second order, not fifth: the cells balance the secant
   `-dB/dT`, which differs from any accurate face value of `s` by
   `O(h^2)`, so a better WENO does not help. With a kink in the lapse
   rate it is first order (6.3e-3, 2.8e-3, 1.3e-3). Spurious velocities at
   t = 2: 2.0e-5 to 1.5e-6.
3. Reconstructing the deviation from a stored reference (section D) is
   steady to round-off (`1e-14` or below), smooth or kinked, with either
   kind of reference (section E): secant face values on the given cells,
   or centered face values on cells moved into discrete balance by a
   Newton solve (they move by 3.0e-6 at N = 32).
4. An entropy pulse of size `eps` on that state, error of `u` over `eps`
   against a fine run: the deviation form gives 3.1e-3 (N = 64) and 7.6e-4
   (N = 128) for every `eps` from 1e-2 to 1e-8; plain WENO5 gives 3.2e-3
   at `eps` = 1e-2, then 6.3e-2, 6.1 and 6.1e2 at 1e-4, 1e-6 and 1e-8.
   Signals below the truncation error are swamped without the reference.
5. Shallow water, a pulse on a lake at rest: reconstructing `h + b`
   instead of `h` gives the same error over smooth bathymetry, errors 1.7
   to 2.3 times smaller over a step and 1.1 to 1.6 times smaller over
   cell-wise random bathymetry.

### C.2 GEMINA-DEC's thermal lakes at rest (`tswe_lp.py`, `lake_lp.cpp`)

The collocated Lie–Poisson form with `B_h = S/2`, `B_S = h/2 + b` at rest;
lakes (a) `s = s0`, `h + b = h0`; (b) flat bottom, `h^2 s` constant; (c)
`h = h0`, `s = s0 exp(-2b/h0)`. Residual of (*) over the size of one of
its terms, 2D, library operators, 16 / 32 / 64 cells:

| Lake | Cells from | Centered | WENO3 | WENO5 |
|---|---|---|---|---|
| a | centre values | 3e-15 / 7e-15 / 2e-14 | 3e-15 / 7e-15 / 2e-14 | 3e-15 / 7e-15 / 2e-14 |
| a | de Rham map | 1.2e-1 / 4.4e-2 / 1.2e-2 | 1.2e-1 / 4.4e-2 / 1.2e-2 | 1.2e-1 / 4.4e-2 / 1.2e-2 |
| b | centre values | 5e-15 / 7e-15 / 1e-14 | 4.6e-3 / 9.9e-4 / 2.1e-4 | 2.5e-3 / 6.8e-4 / 1.7e-4 |
| b | de Rham map | 1.2e-3 / 3.4e-4 / 8.6e-5 | 5.7e-3 / 1.3e-3 / 3.0e-4 | 3.7e-3 / 1.0e-3 / 2.6e-4 |
| c | centre values | 2.0e-3 / 8.0e-4 / 2.3e-4 | 4.7e-2 / 1.7e-2 / 3.6e-3 | 1.6e-2 / 4.6e-3 / 1.4e-3 |
| c | de Rham map | 7.0e-2 / 2.3e-2 / 6.2e-3 | 8.9e-2 / 2.6e-2 / 6.4e-3 | 8.0e-2 / 2.3e-2 / 5.9e-3 |

GEMINA-DEC sets its cells with the de Rham map, so its lake (a) fails for
the reason of B.2 (it would fail the same way with centered transport),
its lake (b) because WENO loses the product rule, and its lake (c) because
no reconstruction meets the secant. In the 1D prototype the ratio form of
section D with secant face values brings all six rows to round-off
(`1e-15`): supplied face values make the given cells an equilibrium,
whichever way they were set.

So the work that matters is the stratified and product cases (properties 1
and 2), a documented way to set discrete equilibria, and for one-density
lakes the accuracy over rough bathymetry (property 3).

## D. Reconstructing the deviation from a reference

### D.1 Offset reference

A reference `alpha_ref` in the space of `alpha` has cell densities `r_m`
and a single-valued face value `r_f` (section E). For any rule `lam(v)`:

```
w_m = v_m - r_m,        a_f = r_f + sum_m lam_m(w) w_m.
```

The epsilon scale is computed from `w`. Then:

- `alpha = alpha_ref + c mu` (`mu` the unit density) gives `a_f = r_f + c`
  exactly, for every `c`: one stored state balances a one-parameter family
  (every lake level with `alpha_ref = -b`);
- at the equilibrium both one-sided reconstructions give `r_f` (property
  2), and the weights see only `w` (property 3);
- the structure the extrusion keeps for any face value (`d L = L d`,
  conservation of `n`-forms, `L_X f = i_X df`) is untouched;
- it applies to every rule of the framework, every degree `k`, and every
  stencil, because it only changes what the rule reads and adds `r_f`.

### D.2 Ratio reference

With a `MixingRatio` carrier `rho` (cell densities `rho_m`, face value
`rho_f` from the same scheme, as now) the reference is a ratio
`sigma_ref` (cells `sigma_ref,m`, faces `sigma_ref,f`):

```
w_m = v_m - sigma_ref,m rho_m,     s_f = sigma_ref,f + (sum_m lam_m(w) w_m) / rho_f,     a_f = rho_f s_f.
```

`alpha = (sigma_ref + c) rho` gives `s_f = sigma_ref,f + c` for every `c`
and every carrier, by the scale invariance that makes uniform ratios exact
now. This is the form the prototype measured (C.1, C.2). The offset is
`sigma_ref rho`, which follows the carrier in time.

### D.3 The same thing by composition

Without limiters the offset form is

```
i_X alpha = i_X^{rule}(alpha - alpha_ref) + i_X^{centered}(alpha_ref),
```

two interior products that exist today, with the same velocity
interpolation and product correction (both are linear in the face
values). The ratio form is the rule applied to
`alpha - sigma_ref rho` plus `sigma_ref,f` times the carrier's flux. So
the first steps need no change to the reconstruction kernels; the kernel
is touched only where limiters need the total face value (section F) and
if the two passes cost too much (N.15).

### D.4 What it does not do

A stored reference balances that state and its affine family. A nonlinear
family (isentropic atmospheres of different entropy, moving water) is
balanced member by member only with a local equilibrium reconstruction
(N.2). In the form of B.1 the isothermal and isentropic families are
balanced without any reference (B.3), which is why the stored reference
is enough for rest states.

## E. Reference face values and discrete equilibria

- **Single valued.** The reference's face value must not depend on the
  upwind side (property 2), so it is never an upwind-biased
  reconstruction: `ReferenceFace::Centered` (centered interpolation of the
  reference's cell densities along the swept axis) or
  `ReferenceFace::Supplied` (read from a form).
- **Order.** At rest the face order does not matter. In motion the
  reference is carried by the perturbation velocity through `r_f`, so the
  face order caps the accuracy of the perturbation: the pulse errors of
  C.1 are second order with either reference. The centered reconstruction is second order now;
  centered face values of order 4 and 6 are new linear rules on the same
  slots (N.4), needed for a WENO5 perturbation to show its order on a
  smooth reference.
- **Which state is the equilibrium.** (*) is a discrete condition (B.2),
  and the de Rham map of a continuous equilibrium does not meet it. Three
  ways to get cells and faces that do, all measured (C.1, C.2):
  1. where the equilibrium is a pointwise relation between the `B_i`
     (lakes with uniform buoyancy, isothermal and isentropic states), set
     the cell-centre values and apply the inverse star,
     `h = ⋆^{-1}(h0 - b)`; no reference is needed;
  2. keep the given cell values, however they were set, and supply the
     face values (*) asks for (the secant `-(dB_rho)_f / (dB_S)_f`, a
     second-order face value by the mean value theorem);
  3. keep centered face values and move the cell values into discrete
     balance by solving (*) with `NonlinearSolver` on the model's own
     residual (a correction of `O(h^p)`, `p` the face order).

  All three are the model's job, since (*) contains its Hamiltonian; the
  library documents them and ships an example (N.12). The first one is
  what GEMINA-DEC's lake (a) needs, with no change to the transport.
- **Time-dependent references** are allowed: the forms are held by
  reference like a carrier, and a changed `Form::state()` invalidates
  cached matrices.
- **Exterior values.** The deviation's inflow data are the exterior values
  of `alpha` minus those of `alpha_ref`, so a reference on an open grid
  carries exterior values too.

## F. Limiters and bounds with a reference

The limiters blend toward the upwind cell value, which is not an
equilibrium face value on a varying reference, so an active limiter would
break property 1. The rules, with the proofs they keep:

- **`FaceBound::Positive`.** The low-order value becomes the upwind cell's
  deviation carried to the face, `a_L = r_f + (a_u - r_u)`, clamped into
  `[0, kappa a_u]`; the face value is blended toward it until it lies in
  that interval. With `alpha_ref = -b` this is the hydrostatic
  reconstruction of Audusse et al. (`h_L = max(0, eta_u - b_f)`). The
  positivity proof only uses `0 <= a_f <= kappa a_u`, so it stands. At an
  equilibrium nothing is blended unless the clamp acts (a face above the
  water).
- **`RatioBounds`.** The bounds stay bounds of the ratio itself, since the
  deviation `sigma - sigma_ref` obeys no maximum principle (the flow
  moves parcels across the reference). The clip target becomes
  `sigma_ref,f + (sigma_u - sigma_ref,u)` where that lies in the
  admissible interval, and the upwind ratio otherwise; the interval always
  contains the upwind ratio, so the proof stands. Local bounds are
  compatible with balance wherever the reference ratio is monotone along
  the axis and its face value lies between its neighbours (true for
  centered order 2 and for the secant); at an extremum of the reference
  `RatioBounds::Relaxed` or `Global` is the documented choice.
- **Limiters of `TODO-extrusion-reconstructions.md`** (TVD, MP, PPM, BVD)
  act inside the rule on `w`, so they are covered by D.1.
- **Partially dry cells** (a lake shore inside a cell) need more than a
  face rule and are not planned (N.8).

## G. Linearization, Jacobians and adjoints

- With a reference the face value is affine in `alpha`:
  `a_f = sum_m lam_m v_m + (r_f - sum_m lam_m r_m)`. The frozen operator
  keeps its linear part (the same weights, frozen at the deviation), and
  the constant part is a lift, as for boundary data (N.14):
  `linearization(X, alpha)` applied to `alpha`, plus the lift, is
  `apply(X, alpha)`.
- `LieDerivative::jacobian()` is unchanged in kind: the Picard
  linearization, and the exact Jacobian of the differentiable rules when
  step 8 of the reconstruction plan lands (`lam + (d lam / d w) w`,
  the same derivative evaluated at the deviation). A static reference adds
  nothing to differentiate. With a ratio reference the offset depends on
  the carrier; its derivative in the carrier is left out, as the
  carrier's is now (N.13).
- `approximate_jacobian_left` and its pairing adjoint read the total face
  value `a_f`, so the momentum term of B.1 is balanced by construction.
  With a smooth upwind switch the derivative of the switch multiplies the
  difference of the two one-sided values, which is zero at the
  equilibrium.
- Matrix-free transposes: the linear part is the existing kernel on the
  deviation; the lift does not enter a transpose.
- Contract: operators with a reference go through
  `check_nonlinear_contract` and the Python mirror.

## H. Walls, block stencils and mapped grids

- **Walls and irregular layouts.** The wall fallbacks of every rule act on
  the deviation, where dropping candidates costs nothing at the
  equilibrium; the reference's face values near walls come from the
  centered rule's own closures, which are single valued. Cut cells of
  dual-hosted forms use their boundary-flux closure on the deviation and
  the centered closure on the reference. Tested on both grid mappings and
  every `AxisLayout`.
- **Block and directional stencils.** The offset form only changes the
  cell values the block reads, so it works on blocks as soon as it works
  on pencils. The ratio form needs mixing ratios on blocks, which step 7
  of the reconstruction plan adds (N.10).
- **Terrain-following grids.** On a mapped grid (*) also holds on the
  faces along the terrain, where a horizontally uniform reference varies
  along the coordinate lines. The mechanism is the same; the reference is
  a reference-grid cochain, and supplied (secant) face values cover every
  face. An atmosphere at rest over a mountain is a test (K).
- **Uniform states on mapped grids.** `alpha_ref` equal to the volume
  form balances one constant. Every constant needs the ratio form with a
  geometric carrier: the carrier is the volume form, its face value is the
  `det J` the flux conversion divides by, and with a flux velocity the
  transport is the given flux times the reconstructed physical density, so
  a uniform density under a discretely divergence-free flux is steady to
  round-off. This is the exact version of what F.1 of the reconstruction
  plan measures (N.11).

## I. Interface

C++ (Python mirrors it, with `reference=` keywords):

```cpp
/// How the face values of a reference are obtained. Never upwind-biased.
enum class ReferenceFace {
    Centered, ///< Centered interpolation of the reference's cell densities (ReferenceState::face_order).
    Supplied  ///< Read from ReferenceState::face_values.
};

/// A reference (equilibrium) state of a reconstruction, held by reference.
struct ReferenceState {
    const Form* form = nullptr;        ///< alpha_ref, in the space of alpha.
    const Form* carrier = nullptr;     ///< rho_ref: with a MixingRatio the reference ratio is form / carrier.
    ReferenceFace face = ReferenceFace::Centered;
    int face_order = 2;                ///< 2, 4 or 6.
    const Form* face_values = nullptr; ///< Supplied: the face densities, a form in the range space.
};
```

- `InteriorProduct::create(vector_space, form_space, scheme, mixing_ratio,
  reference)`, `LieOptions::reference`, `InteriorProduct::reference()` and
  a query for the lift.
- `TypeError` at construction: a reference outside the form space, a
  carrier reference without a `MixingRatio`, supplied face values outside
  the range space or for a degree other than `n`, a face order the grid's
  halo cannot hold.
- No reference means today's numbers, bit for bit (a test).
- `ExtrusionScheme::centered` gains the order of the centered
  reconstruction (2, 4, 6) if N.4 is accepted.

## J. How this fits the reconstruction framework

- The reference wraps a rule: it changes the values the rule reads and
  adds a face value afterwards. It adds no member to `Reconstruction`,
  `WenoWeights` or `ReconstructionOptions`, so every rule that steps 2 to
  7 of `TODO-extrusion-reconstructions.md` add is well balanced with no
  further work, and the comparison study of that plan can run each rule
  with and without a reference.
- Steps 1 and 2 below compose existing operators (D.3) and do not edit
  `src/stag/interior.cpp`, so they do not collide with the reconstruction
  steps in flight. Step 4 (limiters) edits `limit_face()`,
  `mixing_ratio()` and `make_plan()`, the functions step 5 of the
  reconstruction plan also touches; it runs after whichever of the two is
  merged first, rebased on it.
- Dependencies on that plan: its step 1 before step 1 here (done); its
  step 7 before the ratio form on blocks (step 5 here); its
  step 8 before the exact Jacobians (step 6 here).
- Decisions of that plan carried over: time stepping stays in user
  libraries (the study driver has its own loops); exact Jacobians wherever
  the rule is differentiable; bound claims only where they are proved.

## K. The study and the tests

**Study driver** `tests/well_balanced_study.cpp` (built like
`extrusion_study`, not run in CI, its own SSP-RK3 loop), scripts and
results in `tools/studies/well-balanced-weno/` with a `FINDINGS.md`. Models
written with library operators (`d`, Hodge stars, pointwise maps, interior
products and their adjoints):

1. shallow water over smooth, stepped and rough bathymetry, 1D and 2D:
   lake at rest, LeVeque's small pulse (JCP 1998), a near-dry shore with
   `FaceBound::Positive`;
2. thermal shallow water at rest: GEMINA-DEC's three lakes (uniform
   buoyancy over a mountain; flat bottom with `h^2 s` constant; uniform
   depth with buoyancy following the mountain), in the velocity form and
   in the collocated Lie–Poisson form, with cells from centre values and
   from the de Rham map;
3. compressible Euler with gravity, column and x–z slice, with walls:
   isothermal, isentropic, constant Brunt–Väisälä frequency and
   two-lapse-rate rest states; pulses of decreasing amplitude; the
   inertia–gravity wave of Skamarock and Klemp (Mon. Weather Rev. 1994)
   and a rising bubble as moving tests;
4. the atmosphere at rest over a mountain on a terrain-following
   `AnalyticGeometry`, and the uniform-state test on the maps of the
   reconstruction study.

Reported for each rule, with and without a reference: the residual at the
equilibrium, the spurious velocity after a fixed time, the error of a
pulse over its amplitude, convergence of the perturbation, cost per apply.

**Tests**, per step:

- property 1: with a reference, `apply` at `alpha_ref + c mu` (offset) and
  at `(sigma_ref + c) rho` (ratio) equals the reference transport to
  round-off, for both upwind sides, every rule, degree `k = 1..n`, 1D to
  3D, both grid mappings and orientations, periodic and bounded, every
  `AxisLayout`, pencils and blocks;
- property 2: the two one-sided face values agree at the equilibrium, and
  the residual of a perturbed state is bounded by a constant times the
  perturbation;
- property 3: the design order of the rule on a smooth deviation over a
  rough reference;
- model-level balance tests: the pairing-adjoint terms of a two-density
  model at a discrete equilibrium sum to zero, for the three thermal lakes
  of C.2 (with a reference where C.2 says one is needed, and without one
  for lake (a) from centre values and lake (b) with the centered rule);
- structure (`d L = L d`, conservation, `L_X f = i_X df`) with a
  reference; linearization plus lift equals `apply`; Jacobians against
  finite differences; `check_nonlinear_contract`;
- limiters: positivity and ratio bounds under SSP-RK3 at the documented
  CFL with a reference, and no blending at the equilibrium;
- no reference: bit-identical to the current numbers;
- 1, 2 and 4 ranks, grids of at least 4 cells per axis.

## L. Documentation

In each pull request, as `AGENTS.md` asks: a section "Well-balanced
reconstruction" in `products.rst` (the balance condition (*), what is
balanced without a reference, the offset and ratio forms with their
formulas, reference face values, how to build a discrete equilibrium, the
limiter rules and what they guarantee, measured residuals and pulse
errors, short C++ and Python examples, a figure of a pulse on a stratified
state with and without a reference from `make_figures.py`); a theory page
`docs/theory/well-balanced-reconstruction.md` with the derivation of B and
the literature map; Doxygen and NumPy docstrings on `ReferenceState`;
`examples/hydrostatic_balance.{cpp,py}`; `testing.rst`; the README status
list; `TODO.md`.

## M. Order of work

Each step is its own pull request on a new branch, run on Chris's go, and
adds its results to `FINDINGS.md`:

1. **Offset references.** `ReferenceState` with centered faces of order 2
   on `InteriorProduct` and `LieDerivative`, by composition (D.3): action,
   linearization with its lift, transposes, `approximate_jacobian_left`,
   contract, Python; pencils and blocks; tests of properties 1 to 3; the
   study driver with the shallow water cases and the baseline without a
   reference. **Done** (pull request #101):
   the near-dry shore waits for step 4 (face bounds with a reference), and
   the Lie derivative with a reference throws on forms with cut cells and
   with the adjoint fiber term. Findings (`FINDINGS.md` section 1): lakes
   at rest from centre values are steady to round-off for every rule with
   or without a reference, from the de Rham map `O(h^2)` for every rule;
   over a step a smooth pulse converges at 1.8 without a reference and 2.0
   with one (25% smaller error at 200 cells), and with a reference every
   rule gives the same error (the model's); the second interior product
   costs 1.7 to 2.1 times a plain apply in 1D.
2. **Ratio references and supplied faces.** `ReferenceState::carrier` with
   `MixingRatio`, `ReferenceFace::Supplied`; the thermal shallow water and
   Euler cases of the study; `examples/hydrostatic_balance` with both ways
   of building a discrete equilibrium. **Done** (pull request #112):
   ratio references are for scalar `n`-forms with an unbounded
   `MixingRatio`, supplied faces for `n`-forms; on blocks the ratio family
   is exact only for a zero ratio (block weights are not scale
   invariant). Findings (`FINDINGS.md` section 2): a centered ratio
   reference makes thermal lake b exact for every rule and leaves a
   second-order residual on lake c and on stratified columns, the same
   for every rule (worse than WENO5 alone on a stable column); supplied
   secant faces `-dB_h / dB_S` balance every rest state to round-off, from
   de Rham cells too except isothermal columns, and cut the error of a
   pulse over lake c 18 times at 200 cells; a ratio reference costs 2.0
   times a plain apply.
3. **Centered faces of order 4 and 6**, with the centered reconstructions
   of those orders (N.4); perturbation convergence in the study. **Done**
   (pull request #114): `ExtrusionOptions::centered_order` (2, 4, 6;
   `ExtrusionScheme::centered(velocity_order, order)`, pencils only, the
   order drops to 2 within one or two cells of a wall) and
   `ReferenceState::face_order`. Findings (`FINDINGS.md` section 3): on
   transport over a stored smooth reference, face order 2 caps every rule
   at 2, order 4 restores WENO5 and gives 4 to the higher rules, order 6
   gives the errors without a reference for every rule up to WENO7; TENO6
   in smooth regions is the centered reconstruction of order 6. Default
   stays 2.
4. **Limiters with a reference** (section F): `FaceBound::Positive` and
   `RatioBounds` in the kernel; the near-dry and bounded-ratio cases.
   **Done** (pull request #121): with a reference, `FaceBound::Positive`
   (n-forms, offset references) and finite `MixingRatio` bounds on a ratio
   reference read the reference in the kernel: the limited face value is
   frozen weights over the deviation plus a constant per face, in one
   pass; the upwind rule is limited too; linearizations freeze the
   limiter, and a Lie derivative whose limiter reads the reference has no
   exact Jacobian. The bounded ratio product correction acts on the
   deviation from the reference's face ratio, so every `sigma_ref + c`
   stays exact. Findings (`FINDINGS.md` section 4): on a near-dry shore
   the bound keeps the depth nonnegative for every rule (without it every
   upwind-biased rule goes negative, and WENO5 with a reference blows
   up); lakes at rest stay at rest to 1e-13. Ratio bounds keep the ratio
   in bounds to round-off; relaxed and global bounds keep the unbounded
   reference's accuracy (5-8% better than the mixing ratio without a
   reference), local bounds cost 2-11%.
5. **Mapped grids and blocks:** the terrain-following tests, the ratio
   form on block stencils, the geometric carrier for uniform states.
   **Mapped grids done** (pull request #124):
   `ExtrusionOptions::geometric_carrier` (scalar `n`-forms on mapped
   geometries: physical cell integrals of 1 as the densities' measures and
   the physical flux, so the face value is the physical density times
   `F`; no-op on rectilinear grids; cut cells throw) and the
   terrain-following map in the tests. Supplied offset faces and
   `FaceBound` with an offset reference need the carrier on mapped grids.
   Findings (`FINDINGS.md` section 5): with the carrier uniform states are
   kept to round-off by every rule and stencil on perturbed, degree-1 and
   terrain-following grids (without it a truncation error, up to 1e-2 on
   the terrain grid at 64 cells); transport is 3-6 times more accurate for
   upwind, TENO6 and PPM and 5-20% less for WENO3/5; the supplied secant
   ratio reference balances a stratified atmosphere over a mountain to
   round-off for every rule, with or without the carrier. **The ratio
   form on block stencils** (step 5b) done after step 7a of the extrusion
   plan landed (pull request to follow, stacked on #127): unbounded ratio
   references already ran on blocks; the limiters with a reference
   (`FaceBound::Positive` with an offset reference, bounded ratio
   references) now run in the block kernel on `Block`, `Directional` and
   `Sector`, with the reference's constants in the block face value and
   product terms. Findings (`FINDINGS.md` section 7): bounds and
   positivity hold on every stencil at the bounds' CFL (0.125 per axis in
   2D; at 0.2 relaxed and global bounds fail on pencils too); local ratio
   bounds keep the mixing ratio's accuracy; the reference without the bound
   makes even the limited and upwind blocks negative at a dry shore.
6. **Exact Jacobians and conclusions:** exact Jacobians with a reference,
   a fused kernel path if the measured cost asks for it, the docs
   comparison and recommendations, `TODO.md`; this file stays in the
   repository as a record (Chris, 2026-12-11). **Exact Jacobians and the
   one-pass kernel done** (pull request #127, stacked on the
   extrusion plan's step 8a, pull request #122): `derivative_in_form` and
   the exact Lie derivative Jacobian with offset references and with
   ratio references of an unbounded mixing ratio (limiters that read the
   reference stay Picard); an offset reference on scalar n-forms on
   pencils (centered faces or velocity order 2) runs in one kernel pass
   over the deviation that adds cached reference face values
   (`ReferenceState::single_pass`, default on). Findings (`FINDINGS.md`
   section 6): one pass costs 1.00-1.11 times the plain product (two
   passes 1.7-2.0); Newton with a reference takes 2.3-8 iterations per
   implicit step where Picard takes 3.2-24.5, and the reference itself
   cuts Picard's iterations by 10-39%. **The conclusions done** (step
   6b, pull request to follow, stacked on step 5b's): "Choosing a
   reference" in `products.rst` (recommendations by situation with the
   measured numbers), `FINDINGS.md` section 8, a pointer from the theory
   page, and `TODO.md` narrowed to what stays open. No default changed:
   `ReferenceState::face_order` stays 2 (N.3) and is recommended at 6 (or
   the rule's order) for references in motion.

Steps 3, 4 and 5 are independent once step 2 is in.

## N. Open questions, with suggested defaults

Chris asked to start executing the plan on 2026-12-10 without answering
these individually, so the suggested defaults below are the working
decisions; any of them can still be changed in review of the step that
uses it.

1. **Target equilibria.** Rest states only (lake at rest, thermal shallow
   water at rest including GEMINA-DEC's three lakes, hydrostatic
   atmospheres of any stratification) plus
   uniform states on mapped grids, or also moving equilibria (moving
   water, geostrophic balance)? The moving ones involve the kinetic
   energy and potential vorticity operators of the TRiSK plan and have no
   single mechanism. *Default: rest states and uniform states; moving
   equilibria noted in `TODO.md`.*
2. **Mechanism.** A stored reference (deviation form), a local
   equilibrium reconstruction with user callbacks for the equation of
   state, or both? *Default: the stored reference only; in the form of
   B.1 the families a local reconstruction would add are balanced
   already.*
3. **Reference face values.** `Centered` and `Supplied`, default
   `Centered` of order 2? *Default: yes.*
4. **Centered reconstructions of order 4 and 6.** Add them as linear
   rules (for reference faces, and selectable as
   `ExtrusionScheme::centered(velocity_order, order)`)? *Default: yes;
   they are bilinear and non-dissipative like the centered scheme.*
5. **Form of a ratio reference.** The pair `(alpha_ref, rho_ref)` in the
   spaces of the fields (what a model's reference state holds), or a
   0-form of ratios? *Default: the pair.*
6. **Supplied face values.** A form in the range space whose density is
   the face value, for `n`-forms only (other degrees have several swept
   axes per target)? *Default: yes; other degrees use `Centered`.*
7. **Limiters.** The rules of section F (balanced low-order value;
   bounds stay on the ratio, clip target balanced where admissible)?
   *Default: yes.*
8. **Wet and dry.** Positivity with balance up to dry faces, without
   partially dry cells? *Default: yes; partially dry cells in `TODO.md`.*
9. **Degrees.** Offset references for every degree, ratio references for
   `n`-forms only (as `MixingRatio`)? *Default: yes.*
10. **Blocks.** Offset form on blocks in step 1, ratio form on blocks
    after step 7 of the reconstruction plan? *Default: yes.*
11. **Uniform states on mapped grids.** Do the geometric carrier here
    (step 5), or leave uniform-state preservation to the reconstruction
    plan's measurement? *Default: here.*
12. **Discrete equilibria.** An example and a docs section showing the
    three constructions of section E, or a library helper as well?
    GEMINA-DEC's lake (a) shows the trap: cells from the de Rham map are
    not an equilibrium for any reconstruction. *Default: example and docs
    only; the balance condition contains the model's Hamiltonian, and the
    first construction is two library calls (a 0-form and the inverse
    star).*
13. **Time-dependent references.** Allowed, with their derivative left out
    of the Jacobians (as the carrier's is)? *Default: yes.*
14. **Linearization.** `linearization()` returns the linear part and the
    lift is queried separately (as with boundary data), or an affine
    operator? *Default: linear part and lift.*
15. **Kernel.** Compose two passes first and fuse into the kernel only if
    the study shows the cost matters? *Default: yes.*
16. **TRiSK operators.** References for the WENO edge reconstruction of
    `Q` and for a reconstructed `MassFlux`? *Default: not in this plan; a
    `TODO.md` note once both plans have landed.*
17. **Names and places.** `ReferenceState`, `ReferenceFace`,
    `tests/well_balanced_study.cpp`, `tools/studies/well-balanced-weno/`?
    *Default: as written.*
18. **Defaults.** Opt in only: no operator uses a reference unless one is
    passed. *Default: yes.*
