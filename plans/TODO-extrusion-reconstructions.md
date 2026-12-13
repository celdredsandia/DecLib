# Plan: oscillation-limiting, high-resolution reconstructions for the extrusion

This file is a plan, not documentation. It describes a broad exploration of
non-oscillatory, high-resolution reconstructions for the extrusion interior
product (and so for `InteriorProduct` and `LieDerivative`), on rectilinear
and curvilinear grids: what to build, how it fits the code, how the schemes
are compared, and what was decided (section N, Chris's answers in review on
2026-12-09). When the work is done this file stays as its record, the matching items
of `TODO.md` are removed or narrowed, and the measured comparison lives in
the docs and in `tools/studies/extrusion-reconstructions/`.

Scope, as requested: explore a wide variety of oscillation-limiting,
high-resolution reconstructions for the extrusion part of the Lie
derivative, for example TENO schemes and WENO schemes other than the
Jiang–Shu WENO3/WENO5 that exist now, on both rectilinear and curvilinear
grids. The curvilinear work has landed (section A), so the plan builds on
the code as it is on `main`. Steps run one at a time on Chris's go.

Contents

- A. What exists now
- B. What a reconstruction must provide here
- C. A reconstruction framework
- D. Candidate schemes on pencils
- E. Irregular layouts, walls and inflow
- F. Block and directional stencils, and curvilinear grids
- G. Smoothness scale and parameters
- H. Linearization, exact Jacobians and adjoints
- I. What the order of the rest of the operator allows
- J. The comparison study
- K. Tests
- L. Documentation
- M. Order of work
- N. Decisions

---

## A. What exists now

- `ExtrusionScheme` with `Reconstruction::{Centered, Upwind, WENO3, WENO5}`
  (`include/declib/operators/interior_product.hpp`). For each target
  `(k-1)`-cell `T` and each axis `b` it does not span, the densities of the
  `k`-cells `T + b` are reconstructed at `T`.
- **Three stencils** (`ExtrusionStencil`), all in the index space of the
  grid (the reference grid of a mapped geometry):
  - `Pencil`: one-dimensional rows along `b`, six slots (offsets `-2..3`
    from the left neighbour, `ix_slots` in `src/stag/interior.hpp`),
    Jiang–Shu WENO3/WENO5, `recon_side()` and `recon_side_irregular()` in
    `src/stag/interior.cpp`;
  - `Block`: k-exact least-squares candidates of degree `2l` on `(2l+1)^n`
    blocks (`src/stag/block_tables.*`), multi-resolution WENO (Zhu and Shu,
    JCP 375, 2018) with indicators over every mixed derivative;
  - `Directional`: the same polynomials on the central block and `2n`
    axis-shifted blocks, Dumbser–Käser weights (`lambda = 1e5` for the
    central block, power 4).

  Block stencils overshoot by 2–9% of the jump at a square's corners,
  pencils by under 0.2% (`TODO.md`).
- Every reconstruction gives the weights `lam` of a linear combination of
  the cells it reads. Everything downstream (the action, the frozen matrix
  `assemble_in_form`, `apply_frozen`, the matrix-free transposes, the mixed
  operator, the boundary fluxes of cut cells) only sees `lam`, so a new
  scheme is a rule for `lam` given the cell values.
- WENO weights `d_r / (eps + beta_r)^2` with `eps = weno_epsilon * mean
  over the domain of (Delta_b rho)^2` per axis and fiber component (scale
  and shift invariant), floor `1e-100`. The `weno_epsilon` default (1 or
  0.1) is an open question in `TODO.md`.
- `UpwindSwitch::{Sign, Tanh, Algebraic}` blends the left- and right-biased
  reconstructions.
- **Bound-preserving limiters exist:** `FaceBound::Positive` (a per-face,
  time-step-free algebraic flux correction towards the upwind value,
  `0 <= a_f <= kappa a_u`, positivity of densities under a CFL condition)
  and `MixingRatio` (a density carried by a positive density, its ratio
  limited by `RatioBounds::{Local, Global, Relaxed}`), including the
  fourth-order product correction limited through the face's effective
  value. Their derivative is left out of the Jacobians.
- **Mapped geometries:** the extrusion, the Lie derivative and the adjoint
  fiber term run on the reference grid (reference measures, `J^{-1} X` for
  vector velocities, flux over `det J` for fluxes). There is no
  physical-space reconstruction; block stencils exist because
  dimension-split pencils miss cross terms in strongly deformational flow,
  and they are selectable on rectilinear grids too.
- **Restrictions of the block stencils** (`TypeError`): no face bounds, no
  mixing ratios, no smooth upwind switch, no dual-hosted forms on grids
  with walls, no irregular layouts, at least 5 (WENO5) or 3 cells per
  bounded axis.
- **Irregular layouts:** `stag::AxisLayout::{UniformPrimal, UniformDual,
  ShiftedDual, ShiftedBoth}`; pencils read cell extents near walls through
  `moment_weights`.
- `LieDerivative::jacobian()` is the Picard linearization (weights frozen);
  the exact WENO Jacobian is a `TODO.md` item.
- `tests/interior_convergence.cpp` (`declib_interior_convergence`) measures
  rates per reconstruction, degree, dimension, orientation, grid kind,
  geometry and stencil; `Advection.WenoIsNonOscillatory` checks the WENO5
  step overshoot in 1D.

## B. What a reconstruction must provide here

The extrusion reconstructs **densities of k-form cochains** (values over
measures), not the conserved variables of a hyperbolic system, so some
usual criteria change:

1. **Structure is kept by every scheme.** `d L_X = L_X d`, conservation of
   n-forms (`L_X rho = d i_X rho`) and `L_X f = i_X df` (so constant 0-forms
   are steady) hold for any `lam`. Tests check them anyway.
2. **Oscillation means different things by degree.** For an n-form the
   reconstructed density is the transported quantity: positivity
   (`FaceBound`) and, with a carrier, bounds of the mixing ratio
   (`MixingRatio`) are the meaningful guarantees. For a 0-form,
   `L_X f = i_X df` reconstructs the density of `df` (a gradient), so no
   face limiter on it gives a maximum principle for `f`; advected scalars
   that need one are written as a mixing ratio of an n-form. For
   `1 <= k <= n-1` the components mix under the flow, with no maximum
   principle per component. Oscillation limiters still damp spurious
   oscillations of every density row; bound claims and tests are made only
   where this item says they hold.
3. **The reconstruction is one-sided per face** and the extrusion picks
   the side by `theta(u)`, so a scheme supplies a left- and a right-biased
   rule; central-biased schemes (WENO-CU6, TENO6) use one downwind cell
   inside the same slots.
4. **Linear structure for the linearization.** Each scheme is a rule
   `lam(v)` with `v` the cell values, so the Picard linearization, frozen
   assembly and transposes keep working. A posteriori schemes (MOOD) and
   flux-corrected transport with a time step do not fit an operator; time
   stepping stays in user libraries (N.13).
5. **Scale and shift invariance.** The current epsilon makes the weights
   invariant under `alpha -> a alpha + b`; new weight rules keep it
   (section G), because cochain values scale with the cell measures.
6. **Parallel and device friendly.** Rules are pointwise in the cells read
   and run inside the existing Kokkos kernels; no global sweeps except the
   per-axis scale that exists now.

## C. A reconstruction framework

Before adding schemes, split `recon_side()` (and the block equivalents)
into parts that schemes combine, so the catalogue of section D is a set of
small rules rather than copies of the kernel:

- **Stencil family:** the candidate stencils (Jiang–Shu substencils,
  nested multi-resolution stencils, adaptive-order big + small stencils,
  central-biased stencils with a downwind cell) and the target stencil.
- **Candidate polynomials and linear weights:** on uniform cells as
  literal tables (bit-identical to the current WENO3/WENO5); on irregular
  cells from `moment_weights`, **precomputed per axis and cell index** at
  operator construction and stored in a small device table instead of
  being recomputed per face.
- **Smoothness indicators:** Jiang–Shu `beta_r`, plus the global indicators
  some rules need (`tau_5 = |beta_0 - beta_2|` for WENO-Z, the indicator of
  the full stencil for TENO and WENO-AO).
- **Nonlinear weight rule:** JS, mapped (M), Z, Z+, TENO cutoff, adaptive
  order; limiters that act on the reconstructed value (TVD, MP, PPM);
  selection rules (BVD). The existing `FaceBound` and `MixingRatio`
  limiters apply after any rule.

API (C++ and Python mirror):

```cpp
enum class Reconstruction {
    Centered, Upwind, WENO3, WENO5,          // unchanged presets
    Limited,                                 // second-order TVD/MUSCL with a Limiter
    WENO, TENO, AdaptiveOrder, MP5, PPM, BVD // families configured by ReconstructionOptions
};
struct ReconstructionOptions {
    int order = 5;                                   // design order of the family
    WenoWeights weights = WenoWeights::JiangShu;     // JiangShu, Mapped, Z, ZPlus
    Limiter limiter = Limiter::None;                 // minmod, van Leer, MC, Koren, superbee
    Real teno_cutoff = 0;                            // C_T; 0 picks the published value for the order
    TenoCutoff teno_cutoff_kind = TenoCutoff::Sharp; // Sharp or Smooth (N.6)
    bool adaptive_cutoff = false;                    // TENO-A: C_T from a local scale sensor
    // ...
};
```

`ExtrusionOptions` gains a `ReconstructionOptions recon` member next to
`stencil`, `bound` and `ratio_bounds`, and the factories gain
`ExtrusionScheme::teno(order, ...)`,
`ExtrusionScheme::weno(order, WenoWeights, epsilon, ...)`,
`ExtrusionScheme::limited(Limiter)`, `ExtrusionScheme::mp5()`, ... The
existing presets keep their current numbers exactly (a test). The pencil
slot count `ix_slots` grows from 6 to 8 (offsets `-3..4`, decided N.3) so
that seven- and eight-point stencils fit (WENO7, TENO8); `stencil_width()`
reports the width each scheme needs, and the existing topology check
rejects halos that are too narrow.

## D. Candidate schemes on pencils

All of these run on the pencil stencils, on rectilinear grids and on the
reference grid of mapped geometries. Section F carries the ones that have
a multi-dimensional form to the block and directional stencils.

### D.1 Other weights on the WENO5 (and WENO3) stencils

- **WENO-M** (Henrick, Aslam and Powers, JCP 2005): maps the JS weights
  towards the linear weights; restores fifth order at critical points.
- **WENO-Z** (Borges, Carmona, Costa and Don, JCP 2008): weights
  `d_r (1 + (tau_5 / (eps + beta_r))^p)`; less dissipative than JS and M.
  WENO3-Z (Don and Borges 2013) for order 3.
- **WENO-Z+** (Acker, Borges and Costa, JCP 2016): raises the weights of
  less smooth substencils in smooth regions; least dissipative of the Z
  family, more overshoot risk.
- **Local scale-invariant weights** (Don, Li, Van Dao and Wang 2022),
  compared with the current domain-mean epsilon (section G).

### D.2 Targeted ENO (TENO)

- **TENO5, TENO6, TENO8** (Fu, Hu and Adams, JCP 2016 and 2017): candidate
  stencils of increasing width; a smoothness measure `gamma_r =
  (C + tau / (beta_r + eps))^q` normalized to `chi_r` and a **sharp
  cutoff** `delta_r = 0 if chi_r < C_T else 1`; weights are the linear
  weights of the surviving stencils, renormalized. In smooth regions the
  scheme is exactly the linear (optimal) one; at discontinuities whole
  stencils are dropped. TENO6 and TENO8 include downwind cells and are
  checked for stability with the upwind switch.
- **Adaptive TENO (TENO-A, TENO5-A)** (Fu, Hu and Adams, 2017 to 2019, and
  later variants with scale sensors): `C_T` from a local scale sensor.
- **Smooth cutoff** (decided, N.6): the step in `delta_r` replaced by a
  steep sigmoid of `log(chi_r / C_T)`, so the weights are differentiable
  and the exact Jacobian exists (section H). Measured against the sharp
  cutoff.

### D.3 Adaptive order and multi-resolution on pencils

- **WENO-AO(5,3)** (Balsara, Garain and Shu, JCP 2016) and **CWENO /
  CWENO-Z** (Levy, Puppo and Russo 1999; Cravero, Puppo, Semplice and
  Visconti 2018): a big stencil polynomial and small stencils with
  positive linear weights chosen freely, so they work on any irregular
  cells without negative weights, and degrade from 5 to 3 rather than to
  1 near discontinuities.
- **WENO-ZQ** (Zhu and Qiu, JCP 2016): one big stencil and two small ones
  of unequal sizes, simple indicators.
- **One-dimensional multi-resolution WENO** (Zhu and Shu, JCP 2018): nested
  central stencils `1, 3, 5`, the pencil form of the `Block` default, so
  pencils and blocks can be compared like for like.
- **WENO7** (Balsara and Shu, JCP 2000), with JS, Z and TENO weights. WENO9
  needs ten slots and is left out (N.3).

### D.4 Central-biased, low-dissipation WENO

- **WENO-CU6** (Hu, Wang and Adams, JCP 2010): six-point stencil with a
  downwind candidate, weights tending to the sixth-order central scheme in
  smooth regions; shows how much of the upwind dissipation a
  non-oscillatory scheme needs next to the energy-conserving centered
  scheme.
- WENO-SYMBO (Martín, Taylor, Wu and Weirs, JCP 2006) is left out: similar
  aim, optimized weights, harder to keep positive.

### D.5 Limiters

- **TVD / MUSCL limited linear reconstruction** (minmod, van Leer, MC,
  Koren, superbee): second order, the robust baseline between upwind and
  WENO3, and the pencil partner of the limited linear block
  reconstruction (F.3).
- **MP5** (Suresh and Huynh, JCP 1997) and **MP-WENO** (Balsara and Shu
  2000): fifth-order linear (or WENO) value clipped into the
  monotonicity-preserving interval built from local curvatures.
- **PPM with an extremum-preserving limiter** (Colella and Woodward 1984;
  Colella and Sekora, JCP 2008): the standard in tracer transport codes,
  which matches the advection models downstream.
- **Bounds:** the existing `FaceBound::Positive` and `MixingRatio` apply
  after every new rule (they act on the face value and its upwind value
  only), so every family gets positivity and mixing-ratio bounds without
  new limiter code. The Kuzmin bar-state item of `TODO.md` stays
  separate.

### D.6 Selection by boundary variation (BVD)

- **BVD** (Sun, Inaba and Xiao, JCP 2016; Deng, Shimizu and Xiao, JCP 2018,
  THINC-BVD and P_n T_m-BVD), decided N.14: at each face choose between a
  high-order polynomial and a THINC (hyperbolic tangent) reconstruction by
  minimizing the jump between the left and right face values. Both
  one-sided values are already computed for the smooth upwind switch.
  Non-polynomial, so the Picard linearization freezes the THINC slope.
- **TENO-THINC** and **WENO-BVD** are compared if the plain BVD is
  promising.

### D.7 Left out

- **MOOD** (Clain, Diot and Loubère, JCP 2011) and **flux-corrected
  transport** with a time step (Zalesak 1979) need the solution after a
  time step, and time stepping stays in user libraries (N.13); the docs
  say how a user's stepper can combine the operator with them.
- **Hermite WENO**: needs derivative degrees of freedom that cochains do
  not have.

## E. Irregular layouts, walls and inflow

- **Irregular layouts** (`UniformDual`, `ShiftedDual`, `ShiftedBoth` on
  bounded axes, and the irregular boundary cells they create): every
  pencil family takes its candidate weights from the precomputed per-cell
  tables (C), with Jiang–Shu indicators from the cell extents as now.
  Linear weights of WENO5/WENO7 on strongly non-uniform cells can become
  negative; the adaptive-order and multi-resolution families avoid that by
  construction, and the JS/Z/TENO families use the Shi, Hu and Shu
  (JCP 2002) splitting of negative weights where it happens (checked at
  construction). WENO-Z's `tau` on irregular cells uses the indicator of
  the full stencil instead of `|beta_0 - beta_2|`.
- **Walls:** the current rule is kept for every scheme: unusable slots
  remove the candidates that read them and the linear weights of the rest
  are renormalized; TENO does this naturally, MP and PPM fall back to
  one-sided parabolas or to the TVD value. The `TODO.md` items on
  full-order one-sided stencils at outflow and on the cut cells of
  dual-hosted forms are not part of this plan, but the framework is where
  they would plug in.
- **Inflow:** exterior values stay usable only on the upwind side, as now.

## F. Block and directional stencils, and curvilinear grids

### F.1 Reference grid, indicator density

On mapped geometries every scheme runs on the reference grid with
reference densities and velocities, as the existing ones do, so
structure, Picard Jacobian and transposes carry over. Two questions
remain:

- **Indicator density:** the reference density of a smooth physical field
  varies with the Jacobian of the map. On analytic and smooth CG maps that
  variation is smooth; on vertex (degree-1) grids it jumps from cell to
  cell and can trip the indicators (dropping TENO stencils where the field
  is smooth). Option `IndicatorSpace {Reference, Physical}` (decided
  N.10): the indicators, TENO cutoff and MP bounds read the physical
  density (reference density over the cell's `det J`), while the
  reconstruction stays on the reference densities.
- **Uniform-state preservation:** a constant physical n-form advected by a
  discretely divergence-free flux is steady only to the order of the
  scheme in reference space (its reference density is not constant). The
  study measures it for every scheme; a limiter must not make it worse.

### F.2 New weight rules on block and directional stencils

- **Z-type weights on the nested multi-resolution candidates** of `Block`
  and a **TENO cutoff over them** (as in the increasingly high-order
  multi-resolution ENO schemes, arXiv:2311.15504), so the block default
  can be compared with its low-dissipation variants.
- **TENO on directional stencils:** the finite-volume TENO of Ji, Fu et al.
  for unstructured meshes (arXiv:2105.02127, JCP 2021) uses sector
  candidates with the TENO cutoff. With **sector (corner-block)
  candidates** in place of the `2n` axis-shifted blocks (an existing
  `TODO.md` item) this targets the 2–9% corner overshoot of the block
  stencils.
- **Indicators:** those of `Block` (every mixed derivative over the
  reference cell); with `IndicatorSpace::Physical` the same on the
  physical density.

### F.3 Limited linear reconstruction on blocks

Barth–Jespersen, Venkatakrishnan and the multi-dimensional limiting
process (MLP, Park, Yoon and Kim, JCP 2010) on the linear least-squares
polynomial of the `3^n` block: the multi-dimensional analogue of D.5 and
the robust second-order baseline on vertex grids (decided N.16).

### F.4 Lifting the block restrictions the new schemes need

The block stencils reject face bounds, mixing ratios and smooth upwind
switches. Face bounds and mixing ratios act on the face value and its
upwind value only, so they extend to blocks without new limiter logic
(the block kernel has to expose the upwind cell value per face); the
smooth switch needs both one-sided block reconstructions. This plan does
both for blocks, because the comparison (bounded schemes on curvilinear
deformational flow) needs them. Irregular layouts and dual-hosted forms on
grids with walls stay in `TODO.md`.

## G. Smoothness scale and parameters

- The domain-mean epsilon is kept for the JS, M and Z weights; Z and Z+
  also accept a fixed tiny epsilon, because `tau_5` already gives the
  right behaviour at critical points, and the study compares both.
- TENO's cutoff acts on the normalized `chi_r`, which is scale invariant,
  so its `C_T` uses the published values per order (around `1e-5` for
  TENO5, smaller for the wider schemes), `q = 6`, `C = 1`, exposed in
  `ReconstructionOptions`; its epsilon uses the domain-mean scale (the
  papers' fixed `1e-40` is not scale invariant). Z: `p = 2`; AO linear
  weights as in Balsara et al. (decided N.5).
- The study gives the evidence for the open `weno_epsilon` question in
  `TODO.md`: step overshoot and coarse-grid order of each weight rule at
  `weno_epsilon` 1 and 0.1.
- Parameters are checked at construction (`TypeError` out of range).

## H. Linearization, exact Jacobians and adjoints

- **Picard linearization:** every scheme gives `lam(v)`; freezing `lam`
  gives the linearization `LieDerivative::jacobian()` uses now, so frozen
  assembly, `apply_frozen`, the matrix-free transposes and the mixed
  operator work for every scheme with no new kernel code.
- **Exact Jacobian where possible** (decided N.7; closes the `TODO.md`
  item): the derivative of `lam(v) . v` in `v` is
  `lam + (d lam / d v) . v`, mechanical for the differentiable rules (JS,
  M, Z, Z+, adaptive order, multi-resolution on pencils and blocks,
  Dumbser–Käser, smooth-cutoff TENO), with the smooth upwind switch and,
  where it is differentiable, the `FaceBound` blend (a min of smooth
  functions: its active branch). Sharp TENO, MP, TVD and BVD are piecewise
  smooth: they get the derivative of their active branch as a generalized
  Jacobian and keep `has_exact_jacobian() == false`. Each exact Jacobian
  gets its matrix-free transpose (scatter kernel, per `AGENTS.md`).
- **Contract:** every new scheme goes through `check_nonlinear_contract`
  in `tests/test_contract.cpp` and the Python mirror.

## I. What the order of the rest of the operator allows

- **Sixth-order product correction** (decided N.12, in this plan, step 3):
  the fourth-order average of `u^b a_b` over the target caps the order at
  four for `k >= 2` with velocity orders 4 and 6. The sixth-order
  correction adds the `h^4` terms of the product average (fourth
  derivatives and the mixed second-derivative products along the axes the
  target spans), with the density derivatives from the reconstruction
  (pencils: from neighbouring targets; blocks: from the degree-4
  polynomial of level 2) and limited through the face's effective value
  like the fourth-order term. It closes the `TODO.md` item and lets WENO7,
  TENO6/8 and WENO-CU6 show their order for every degree.
- Caps that stay, which the study reports instead of blaming the
  reconstruction: the second-order fiber term of bundle-valued forms; the
  second-order flux conversion on curved maps (face flux over `det J` at
  the face centre caps velocity orders 4 and 6 for flux velocities;
  vector velocities keep them); outflow and cut-cell closures.
- The study separates the spectral properties (dissipation and
  dispersion, which do not depend on these caps) from measured orders.

## J. The comparison study

A study driver, `tests/extrusion_study.cpp` (built like
`interior_convergence`, not run in CI; its own SSP-RK3 and
implicit-midpoint loops, like `test_advection.cpp`, with no library time
stepping, N.13), and scripts and results in
`tools/studies/extrusion-reconstructions/` with a `FINDINGS.md`; large
outputs go to the project files (N.11). It runs every scheme on:

1. **Order on smooth data:** `interior_convergence` gains the new schemes
   (`--recon name[:options]`) next to its geometry and stencil options,
   plus a test at critical points (`sin(pi x - sin(pi x)/pi)`, Henrick et
   al.), 1D to 3D, `k = 0..n`, both orientations, periodic and bounded
   layouts.
2. **Spectral properties:** the approximate dispersion relation (Pirozzoli,
   JCP 2006) from the operator applied to small-amplitude Fourier modes on
   a periodic 1D grid.
3. **Discontinuities in 1D:** Jiang–Shu's combination (Gaussian, square
   wave, triangle, ellipse) for 1 and 10 periods with SSP-RK3 at fixed
   CFL: L1 error, overshoot and undershoot, total variation increase, new
   extrema.
4. **2D transport:** solid-body rotation of LeVeque's slotted cylinder,
   cone and hump (Zalesak 1979; LeVeque 1996), and the reversible
   deformational flows of Nair and Lauritzen (JCP 2010): L1/L2/Linf,
   bounds, their mixing diagnostics, for 2-forms (densities, with and
   without `FaceBound`), mixing ratios, 0-forms, and the Lie advection of a
   1-form; pencils against blocks and directional stencils (the corner
   overshoot).
5. **3D:** one deformational flow at coarse resolution.
6. **Implicit stepping:** implicit midpoint with Picard and with Newton on
   the exact Jacobian: nonlinear iterations per step and robustness at
   large CFL.
7. **Curvilinear:** the 2D cases on the polar annulus (analytic), a wavy CG
   degree-2 map and a randomly perturbed vertex grid, both indicator
   spaces, all stencils, plus the uniform-state test.
8. **Cost:** time per apply and per frozen assembly on the OpenMP backend
   (GPU when that `TODO.md` item is done), relative to WENO5-JS.

## K. Tests

Per scheme, in the pull request that adds it:

- design order on smooth periodic data in 1D–3D for `k = 0..n` at small
  grids, on irregular layouts where the scheme supports them;
- the presets reproduce the current numbers bit for bit after the
  framework refactor;
- structure: `d L = L d`, conservation of n-forms, `L_X f = i_X df`, to
  round-off;
- Picard Jacobian applied to `alpha` gives `L_X alpha` (no inflow data);
  exact Jacobians against finite differences; `check_nonlinear_contract`;
- non-oscillation: `Advection.WenoIsNonOscillatory` becomes a table over
  schemes and stencils with a bound per scheme on the step overshoot;
- bounds: positivity with `FaceBound` and mixing-ratio bounds kept under
  SSP-RK3 at the documented CFL for every family and on block stencils;
- curvilinear: rates on an analytic map, pencils and blocks;
- 1, 2 and 4 ranks, grids of at least 4 cells per axis.

## L. Documentation

In each pull request, as `AGENTS.md` asks: `products.rst` gets a section
on reconstructions with a subsection per family (definition, parameters,
measured orders, overshoot, the spectral plot drawn in
`docs/user-guide/figures/make_figures.py`, short C++ and Python examples),
and at the end a comparison table with recommendations per use (smooth
flows, discontinuous tracers, positive densities, implicit stepping,
curvilinear vertex grids) and a note on combining the operator with a
posteriori limiting in a user's time stepper. Doxygen and NumPy
docstrings on `ReconstructionOptions` and the factories, `testing.rst`,
README status list, `TODO.md`.

## M. Order of work

Each step is its own pull request on a new branch, run on Chris's go, and
adds its schemes to the study and its results to `FINDINGS.md`:

1. **Framework:** `ReconstructionOptions`, the split of section C on
   pencils and blocks, precomputed irregular-cell tables, eight slots,
   presets bit-identical, Python, the study driver with benchmarks J.1–J.3
   for the existing schemes (the baseline).
   *Done (this step's pull request).* As built: `Reconstruction::WENO` with
   `ReconstructionOptions {order, weights}` (orders 3 and 5,
   `WenoWeights::JiangShu`; `weno(order, weights, ...)`; Python
   `ReconstructionOptions`, `WenoWeights`, spec `"weno:<order>:<weights>"`
   in the binding); the generic engine builds candidates, linear weights
   and Jiang–Shu indicator matrices for any odd order up to 7 (enabled
   orders are validated in `ExtrusionScheme::create`, so later steps only
   widen that check); irregular-cell tables per axis and global index,
   built on the host once per operator (`RtEntry`, also used by the presets
   on irregular cells, with the presets' arithmetic); `ix_slots = 8` with an
   active window per scheme; block weight rules behind `mr_block_weights`
   and `dk_block_weight` (keyed by `IxGrid::weights`). Presets stay
   bit-identical (a scratch dump of apply, linearization, transposes and
   Lie Jacobians over every grid kind and stencil compared byte for byte);
   the family equals the presets to round-off (`tests/test_reconstructions.cpp`).
   Study: `tests/extrusion_study.cpp` (critical, spectral, jiangshu),
   `interior_convergence` takes spec lists (`tests/recon_spec.hpp`, with
   `@<eps>`), `tools/studies/extrusion-reconstructions/run_baseline.sh`,
   `plot_study.py`, `results/`, `FINDINGS.md`.
2. **WENO weights:** WENO-M, WENO-Z, WENO-Z+, WENO3-Z; epsilon options
   (G); spectral plots.
   *Done (this step's pull request).* As built: `WenoWeights {Mapped, Z,
   ZPlus}`, `ReconstructionOptions::z_power` (Z only), `zplus_lambda`
   (Z+ only; 0 gives `N_b^(-2/3)` per axis), `epsilon_scale`
   (`EpsilonScale::DomainMean`, `Fixed`) and `fixed_epsilon` (1e-40);
   tau_3, tau_5 (and tau_7 for step 4) in `z_tau`; mapped, Z and Z+ fall
   back to Jiang–Shu at faces where wall candidates are dropped. The local
   scale-invariant weights of Don et al. (D.1) are left out (see
   `TODO.md`). Results: `FINDINGS.md` section 2 (order 5: Z or Z+ with
   the fixed epsilon best; order 3: Z with the domain-mean epsilon).
3. **TENO and the sixth-order product correction:** TENO5, TENO6, TENO8,
   adaptive and smooth cutoffs; WENO-CU6; the sixth-order product
   correction (I).
   *Done (this step's pull request).* As built: `Reconstruction::TENO`
   (orders 5, 6, 8; `teno(order, cutoff, ...)`), `WenoWeights::CentralUpwind`
   (order 6), `TenoCutoff {Sharp, Smooth}`, `ReconstructionOptions::
   gamma_constant`, `gamma_power`, `teno_cutoff`, `teno_cutoff_kind`,
   `teno_steepness`, `adaptive_cutoff`; spec `"teno:<order>[:opts]"`.
   Candidate sets with least-squares linear weights and Gauss-quadrature
   indicator matrices built on the host (`make_cand_tables`, also for the
   big stencil's indicator); where the big stencil is not available they
   fall back to the WENO family with Jiang–Shu weights of order 5 (7 for
   TENO8). tau_8 is taken like tau_6 and the TENO6/TENO8 cutoffs are
   1e-7/1e-8 (to confirm, see `TODO.md`). The sixth-order product applies
   at velocity order 6 on pencils, up to 13 targets with fourth-order
   velocities at the extra ones (stencil width unchanged); it falls back to
   fourth order near walls and irregular cells, with face bounds (it broke
   the mixing-ratio cell bounds near vacuum), and on blocks (moved to
   step 7). Results: `FINDINGS.md` section 3 (TENO6/TENO8 with a tiny
   epsilon best so far; the domain-mean epsilon is wrong for TENO and CU6;
   cutoff variants indistinguishable; TENO8's wall rates erratic).
4. **Adaptive order and multi-resolution on pencils:** WENO-AO(5,3),
   CWENO-Z, WENO-ZQ, 1D multi-resolution WENO, WENO7 (JS, Z, TENO weights).
   *Done (this step's pull request).* As built: `Reconstruction::
   AdaptiveOrder` with `AdaptiveOrderScheme {WenoAO, CentralWenoZ, WenoZQ,
   MultiResolution}` (order 5, big stencil -2..2,
   `ReconstructionOptions::adaptive`, `linear_weight_high`,
   `linear_weight_low`; `adaptive_order(scheme, epsilon, velocity_order)`;
   spec `"ao:<scheme>[:hi=][:lo=][:p=][:eps=]"`), WENO order 7 with every
   weight rule (tau_7 of Castro, Costa and Don) and TENO order 7 (the WENO7
   candidates, tau_7, CT 1e-7). Tables (`AoTables`) built on the host per
   face like the candidate tables; fallback to the WENO family with
   Jiang–Shu weights of order 5 (7) where the big stencil is cut. The
   multi-resolution indicators measure q_l, not the hierarchical p_l (which
   cost order); the block stencils got the same fix. Results:
   `FINDINGS.md` section 4 (WENO7-Z with a tiny epsilon is the best bounded
   scheme so far; the adaptive-order family does not beat WENO5-Z; WENO-ZQ
   and MR-WENO not scale invariant and overshoot; TENO7 adds nothing over
   TENO6).
5. **Limiters:** TVD limited linear, MP5 and MP-WENO, extremum-preserving
   PPM, `FaceBound` and `MixingRatio` after every rule; 2D benchmarks J.4.
   *Done (this step's pull request).* As built: `Reconstruction::{Limited,
   MP5, PPM}`, `SlopeLimiter {Minmod, VanLeer, MonotonizedCentral, Koren,
   Superbee}` (`ReconstructionOptions::limiter`, default MC),
   `monotonicity_preserving` (the MP clip after WENO, TENO and
   AdaptiveOrder) and `mp_alpha` (4); factories `limited`, `mp5`, `ppm`;
   specs `"limited:<limiter>"`, `"mp5[:alpha=]"`, `"ppm"`, family options
   `mp`, `alpha=`. Face values are linear forms in -2..2 built by
   selections and frozen-ratio products, so the frozen weights are exact.
   TVD next to a wall with one neighbour uses the one-sided slope; MP5 and
   PPM fall back to WENO5 where -2..2 is not uniform and usable (a TVD-MC
   fallback cost an order at walls). The study driver gained `transport2d`
   (solid-body rotation, LeVeque's swirling deformation, density / ratio /
   0-form / 1-form, Lauritzen–Thuburn mixing diagnostics, block and
   directional tokens). Results: `FINDINGS.md` section 5 (MP5 = WENO5-Z-MP
   with the domain-mean epsilon, the best nearly bounded order-5 scheme;
   the clip does nothing after a fixed tiny epsilon; PPM the cleanest
   mixing; superbee the only competitive TVD limiter on discontinuities but
   compressive; minmod and van Leer dominated; 2D pencils need `FaceBound`
   for strict bounds; 0-forms are not bounded by any limiter).
6. **BVD:** THINC-BVD with the best polynomial schemes of steps 2–5.
   *Done (this step's pull request).* As built:
   `ReconstructionOptions::bvd` and `thinc_beta` (1.6) after WENO (orders
   3, 5, 6), TENO (5, 6), AdaptiveOrder, Limited, MP5 and PPM; the
   cell-wise total boundary variation of Sun, Inaba and Xiao with the
   neighbours' face values from the same candidate (pencils shifted one
   cell upwind); THINC's face value is a convex combination of the two
   neighbours with a frozen ratio, so the frozen weights are exact. Runs
   where -3..3 are uniform and inside the domain (stencil width 4); the
   rule stands at walls and on irregular cells; WENO7/TENO7/TENO8 throw
   (they would need a fifth halo layer). Specs `:bvd`, `:beta=`. Results:
   `FINDINGS.md` section 6 (BVD keeps every base's order; sharpens steps
   for WENO3-Z, WENO5-Z, MC, MP5 and in 2D for all but TENO6/CU6/PPM;
   strongly non-monotone in beta; unstable after the domain-mean epsilon,
   so it needs a fixed epsilon, the MP clip or a limiter). TENO-THINC
   is TENO6 with BVD here; the multi-stage P_n T_m selection of Deng et al.
   (2018) is not built.
7. **Blocks and curvilinear:** indicator space (F.1), Z and TENO weights on
   multi-resolution blocks, TENO on sector candidates (F.2), limited
   linear blocks (F.3), face bounds, mixing ratios and smooth switches on
   blocks (F.4); benchmarks J.5 and J.7.
   Split by Chris into three pull requests: 7a (F.4, F.1, J.7), 7b (F.2),
   7c (F.3, J.5).
   *Done (7a, this step's first pull request).* As built: `FaceBound`,
   `MixingRatio` and the smooth `UpwindSwitch` on `Block` and `Directional`
   (the face weights and the product correction over the block's cells are
   clipped; the smooth switch blends both sides and adds the slope term to
   the velocity linearization); `IndicatorSpace {Auto, Reference,
   Physical}` (`ExtrusionOptions::indicators`, Python `indicators=`, stencil
   spec suffix `/ref`, `/phys` in the study driver): with `Physical` the
   nonlinear weights, epsilon scale, TENO cutoff and block indicators read
   the physical densities (a table of `|C|_ref / |C|_phys` per cell) and
   are applied to the reference densities; `Auto` is `Physical` on
   degree-1 polynomial grids only. Limiter decisions stay on the reference
   densities, and the physical indicators get an epsilon floor `(1e-10
   max|rho|)^2` and a shift by the density next to the face, so a uniform
   state gets the linear weights. Fixed on the way: `clip_theta` returned a
   negative or huge theta when the base value was past its bound by
   round-off (pencils too), and the frozen block flux is now written as
   differences (cancellation with large derivative weights), and a block
   face whose carrier is a small difference of large terms (next to
   vacuum) takes the upwind ratio (amplification above 1e6). The study
   driver gained the `curvilinear` mode (annulus, wavy degree-2 map,
   jittered vertex grid, Cartesian; density and uniform state) and
   `run_curvilinear.sh`. Results: `FINDINGS.md` section 7.
   *Done (7b).* As built: `WenoWeights::Z` (WENO order 3 or 5) and
   `Reconstruction::TENO` (order 5) on `Block` (the nested candidates, tau
   unsquared, TENO keeps `q_1`), `Directional` and the new
   `ExtrusionStencil::Sector` (the 2^n corner blocks shifted by +-L along
   every axis; TENO keeps the smoothest candidate); other rules, TENO above
   order 5, the MP clip and the adaptive cutoff throw `TypeError` on
   blocks. With the fixed epsilon the rules are scale invariant, so a
   uniform ratio under global bounds is exact on `Block` too. Study:
   `run_block_weights.sh`, `FINDINGS.md` section 7b: the corner overshoot
   (15-17%) is not a matter of candidates or rules; TENO on sectors halves
   the undershoot; fixed-epsilon Z/TENO multi-resolution blocks are
   bounded but clip extrema (L1 11-34% worse).
   *Done (7c).* As built: `Reconstruction::Limited` on `Block` is the
   linear least-squares polynomial of the 3^n block (exact on the cell)
   limited by `BlockLimiter` {`BarthJespersen` (default), `Venkatakrishnan`
   (`venkatakrishnan_k`, epsilon^2 = K^3 times the domain mean of the
   squared neighbour differences), `MultiDimensional` (MLP-u1,
   vertex-local bounds)}, phi the minimum over the 2^n vertices;
   wall vertices of shifted blocks are not limited; frozen weights and the
   product correction 2 phi G_t as for the pencils. MP5 and PPM and
   Limited on `Directional` or `Sector` throw `TypeError`. The study driver
   gained `transport3d` (LeVeque's 3D swirl, J.5). Study:
   `run_limited_blocks.sh`, `FINDINGS.md` section 7c: Barth-Jespersen and
   MLP blocks bounded in 2D and 3D without face bounds; more diffusive than
   MC pencils on Cartesian grids (L1 +10% 2D, +27% 3D), better on the
   jittered vertex grid (0.564 against 0.655); Venkatakrishnan and MLP are
   removal candidates; WENO5 blocks in 3D cost 9 times the pencils.
8. **Exact Jacobians** for the differentiable rules and their transposes
   (H); implicit benchmarks J.6.
   *Done (8a, pencils).* As built: the pencil reconstruction kernels are
   templated on the number type; `recon_derivative` runs them on
   forward-mode dual numbers (one derivative per pencil slot) and gives
   `lam + (d lam / d v) . v`, which replaces the frozen weights in the
   face plan (`IxGrid::derivative`), so assembly, apply and the matrix-free
   transpose are those of the Picard path.
   `InteriorScheme::is_differentiable_in_form()` (WENO family, AO, smooth
   fixed-cutoff TENO with `EpsilonScale::Fixed`, no MP clip, pencils, no
   face bound), `InteriorProduct::derivative_in_form()` (also the
   active-branch derivative of MP5, PPM, TVD, THINC-BVD and sharp TENO),
   `has_exact_jacobian_right()` / `exact_jacobian_right()` (new virtuals
   of `BilinearOperator`, used by `jacobian()` and the composed
   operators), so `LieDerivative::jacobian()` is exact for those schemes
   and `approximate_jacobian()` stays Picard. Deviations from H: face
   bounds and the mixing ratio throw in `derivative_in_form` (no
   active-branch derivative of the limiter yet), and the domain-mean
   epsilon is held fixed (its rank-one term is left out), both in
   `TODO.md`. Study: `run_implicit.sh`, `FINDINGS.md` section 8: Newton 3-4
   iterations per step at CFL <= 1 against 11-28 for Picard; at CFL 4-16
   10-16 and almost every step converged, where Picard stalls; smooth TENO
   gains little (steep cutoff); Picard with the domain-mean epsilon
   converges at every CFL number.
   *Done (8b, blocks).* As built: the block weight rules (multi-resolution
   Jiang-Shu/Z/TENO, Zhu and Shu's beta_1, directional and sector weights)
   are templated on the number type and run on dual numbers in their few
   inputs (indicators, beta_1 slopes, the physical-indicator epsilon
   floor), chained to the cells through the gradients of the indicators;
   the limited blocks differentiate phi of the active vertex.
   `is_differentiable_in_form()` covers the block rules with
   `EpsilonScale::Fixed` (block limiters: active branch). Study:
   `run_implicit_blocks.sh` (mode `implicit2d`, 2D solid-body rotation),
   `FINDINGS.md` section 8b: on multi-resolution blocks Newton 3-4
   iterations per step at CFL 1 against 14-27 for Picard; directional and
   sector Z weights are easy for Picard (3-7) and Newton saves a third;
   smooth TENO gains nothing, as on pencils.
9. **Conclusions:** the comparison table and recommendations in the docs,
   proposed defaults for Chris (N.4), dominated schemes removed (N.2);
   update `TODO.md` and keep this file as the record of the work
   (finished plans stay in the repository).
   *Done (this step's pull request); the plan is complete.* As built:
   benchmark J.8 (mode `cost`, `run_cost.sh`, `FINDINGS.md` section 9.1:
   the apply time hardly depends on the pencil rule, upwind 0.86-0.94 of
   WENO5; blocks 23 times in 3D); "Choosing a reconstruction" in the docs
   (recommendations by use, cost, a posteriori limiting in a user's
   stepper), with "Defaults" and "Removed reconstructions". Chris chose
   (2026-12-12) to remove the mapped weights, WENO-ZQ and the 1D
   multi-resolution WENO, TENO7, the minmod and van Leer limiters and the
   Venkatakrishnan and MLP block limiters (reasons and numbers in
   `FINDINGS.md` section 9.2; Z on directional/sector blocks and CWENO-Z
   stay), and the defaults: `WenoWeights::Z` and the new
   `EpsilonScale::Auto` (`resolved_epsilon_scale()`: fixed for Z of orders
   5 and 7, WENO-CU6, TENO, the adaptive-order family, also on directional
   and sector candidates; domain mean for Jiang-Shu, Z+, order 3, `Block`
   and the rest), and THINC-BVD after an order-5 or order-6 rule on the
   domain-mean epsilon throws unless the MP clip runs first. Deviation from
   the card: order 3 keeps BVD on the domain mean (WENO3-Z + BVD measured
   bounded, section 6.4). The presets and `Centered` stay as they were;
   names show the epsilon only where it differs from the automatic choice
   (`-dm`, `-eps<e>`).

Steps 2–7 are independent once step 1 is in; step 8 needs the rules it
differentiates.

## N. Decisions

Chris answered every question in review on 2026-12-09:

1. **Scope:** all families of section D except MOOD, FCT and Hermite WENO.
2. **Schemes that perform poorly** are removed in step 9, with their
   results kept in `FINDINGS.md`.
3. **Widest pencil stencil:** eight slots (WENO7, TENO8), no WENO9.
4. **Defaults:** unchanged until step 9 (`Centered` default,
   `ExtrusionScheme::weno()` stays Jiang–Shu); step 9 proposes new defaults
   from the evidence.
5. **Parameters:** published values, exposed, epsilon scaled as now.
6. **Smooth TENO cutoff:** needed; `TenoCutoff::Smooth` is provided, sharp
   stays the default until step 9.
7. **Exact Jacobian:** in this plan, wherever the rule is differentiable
   (step 8).
8. **Bound semantics:** face-value limiters in the operator; the solution
   bound holds under the documented SSP CFL condition, not enforced by the
   operator (as `FaceBound` already does).
9. **Bound claims:** oscillation limiters for every degree; bound claims and
   tests only where B.2 says they hold.
10. **Indicator space:** `Reference` on analytic and smooth CG maps,
    `Physical` on vertex grids; the user can override.
11. **Results:** `tools/studies/extrusion-reconstructions/` plus the table
    in `products.rst`; large outputs in the project files.
12. **Sixth-order product correction:** added to this plan (step 3).
13. **Time stepping stays in user libraries:** the study driver has its own
    loops; no library time-stepping API; MOOD and FCT are left to users.
14. **BVD and THINC:** included (step 6).
15. **Operators:** everything built on `ExtrusionScheme` gets the new
    schemes; `SkewLieDerivative` stays centered-only.
16. **Limited linear block reconstruction** (Barth–Jespersen,
    Venkatakrishnan, MLP): included.
