# Plan: oscillation-limiting, high-resolution reconstructions for the extrusion

This file is a plan, not documentation. It describes a broad exploration of
non-oscillatory, high-resolution reconstructions for the extrusion interior
product (and so for `InteriorProduct` and `LieDerivative`), on rectilinear
and curvilinear grids: what to build, how it fits the code, how the schemes
are compared, and which questions are open (section N, with suggested
defaults). When the work is done this file is deleted, the matching items of
`TODO.md` are removed or narrowed, and the measured comparison lives in the
docs and in `tools/studies/extrusion-reconstructions/`.

It assumes that every step of `TODO-curvilinear-geometry.md` has landed:
mapped geometries, the reference-space pencil extrusion (its I.2), the
physical-space block-stencil extrusion (its I.3: centered, upwind,
multi-resolution WENO3/WENO5 by default and Dumbser–Käser directional
stencils as an option) and `ReconstructionSpace {Reference, Physical}`.

Scope, as requested: explore a wide variety of oscillation-limiting,
high-resolution reconstructions for the extrusion part of the Lie
derivative, for example TENO schemes and WENO schemes other than the
Jiang–Shu WENO3/WENO5 that exist now, on both rectilinear and curvilinear
grids. No code is written until the questions of section N are decided.

Contents

- A. What exists now
- B. What a reconstruction must provide here
- C. A reconstruction framework
- D. Candidate schemes on one-dimensional pencils
- E. Irregular cells, walls and inflow
- F. Curvilinear grids
- G. Smoothness scale and parameters
- H. Linearization, exact Jacobians and adjoints
- I. What the order of the rest of the operator allows
- J. The comparison study
- K. Tests
- L. Documentation
- M. Order of work
- N. Open questions and suggested defaults

---

## A. What exists now

- `ExtrusionScheme` with `Reconstruction::{Centered, Upwind, WENO3, WENO5}`
  (`include/declib/operators/interior_product.hpp`), dimension split in
  index space: for each target `(k-1)`-cell `T` and each axis `b` it does
  not span, the densities of the `k`-cells `T + b` along `b` form a
  one-dimensional row, and the kernel reconstructs the density at `T` from
  six slots (offsets `-2..3` from the left neighbour,
  `src/stag/interior.cpp`, `recon_side()` and `recon_side_irregular()`).
- Every reconstruction returns the weights `lam[6]` of a linear
  combination of the slots. Everything downstream (the action, the frozen
  matrix `assemble_in_form`, `apply_frozen`, the matrix-free transposes,
  the mixed operator, the boundary fluxes of cut cells) only sees `lam`.
  That is what makes new schemes cheap to add: a scheme is a rule for
  `lam` given the slot values.
- WENO weights `d_r / (eps + beta_r)^2` with `eps = weno_epsilon * mean
  over the domain of (Delta_b rho)^2` per axis and fiber component
  (scale and shift invariant, `O(h^2)` for smooth data), with a floor of
  `1e-100` (the NaN fix of PR #17). `weno_epsilon` default 1; the 0.1
  alternative is an open question in `TODO.md`.
- `UpwindSwitch::{Sign, Tanh, Algebraic}` blends the left- and
  right-biased reconstructions with `theta(u)`.
- On irregular cells (dual-uniform and shifted wall layouts, and after the
  curvilinear plan stretched orthogonal maps) `recon_side_irregular()`
  builds the candidate polynomials, their linear weights and Jiang–Shu
  indicators from the cell extents (`moment_weights`).
- Near walls: unusable slots drop WENO5 substencils (linear weights
  renormalized), WENO3 falls back to one-sided linear, then to the upwind
  cell; exterior values are inflow data on the upwind side only.
- `LieDerivative::jacobian()` is the Picard linearization (weights frozen);
  the exact WENO Jacobian is a `TODO.md` item.
- `tests/interior_convergence.cpp` measures rates per reconstruction,
  degree, dimension, orientation and grid kind;
  `Advection.WenoIsNonOscillatory` checks the WENO5 step overshoot in 1D.
- After the curvilinear plan: physical-space block stencils with k-exact
  least-squares candidates, multi-resolution WENO (nested `1, 3^n, 5^n`
  blocks, Zhu–Qiu) and Dumbser–Käser directional stencils.

## B. What a reconstruction must provide here

The extrusion reconstructs **densities of k-form cochains** (values over
measures), not conserved variables of a hyperbolic system, so some usual
criteria change:

1. **Structure is kept by every scheme.** `d L_X = L_X d`, conservation of
   n-forms (`L_X rho = d i_X rho`) and `L_X f = i_X df` (so constant
   0-forms are steady) hold for any `lam`. New schemes cannot break them;
   tests check them anyway.
2. **Oscillation means different things by degree.** 0-forms (advected
   scalars) satisfy a maximum principle; n-forms (densities) are positive
   and conserved; for `1 <= k <= n-1` the components mix under the flow
   (stretching), so there is no maximum principle per component. Limiters
   still damp spurious oscillations of each density row, but
   bound-preservation claims (and tests) are only made for 0- and n-forms.
3. **The reconstruction is one-sided per face** and the extrusion picks
   the side by `theta(u)`, so a scheme supplies a left- and a
   right-biased rule; central-biased schemes (WENO-CU6, TENO6) use one
   downwind cell inside the same six slots.
4. **Linear structure for the linearization.** Each scheme must be
   expressible as `lam(v)` with `v` the slot values, so the Picard
   linearization, frozen assembly and transposes keep working. Schemes
   that are not of this form (a posteriori MOOD, flux-corrected transport
   with a time step) do not fit an operator and stay out (N.1).
5. **Scale and shift invariance.** The current epsilon makes the weights
   invariant under `alpha -> a alpha + b`; new weight rules should keep it
   (section G), because cochain values scale with the cell measures.
6. **Parallel and device friendly.** Reconstructions are pointwise in the
   six (or eight) slots and run inside the existing Kokkos kernels; no
   global sweeps except the per-axis scale that exists now.

## C. A reconstruction framework

Before adding schemes, split `recon_side()` into parts that schemes
combine, so the catalogue of section D is a set of small rules rather than
a set of copies of the kernel:

- **Stencil family:** the candidate stencils (Jiang–Shu substencils,
  nested multi-resolution stencils, adaptive-order big + small stencils,
  central-biased stencils with a downwind cell) and the target stencil.
- **Candidate polynomials and linear weights:** on uniform cells as
  literal tables (bit-identical to the current WENO3/WENO5); on irregular
  cells from `moment_weights`, **precomputed per axis and cell index** at
  operator construction and stored in a small device table instead of
  being recomputed per face as now.
- **Smoothness indicators:** Jiang–Shu `beta_r`, plus the global
  indicators some rules need (`tau_5 = |beta_0 - beta_2|` for WENO-Z,
  the indicator of the full stencil for TENO and WENO-AO).
- **Nonlinear weight rule:** JS, mapped (M), Z, Z+, TENO cutoff, adaptive
  order, plus limiters that act on the reconstructed value (MP, TVD,
  bound preserving) and selection rules (BVD).

API (C++ and Python mirror):

```cpp
enum class Reconstruction {
    Centered, Upwind, WENO3, WENO5,          // unchanged presets
    Limited,                                 // second-order TVD/MUSCL with a Limiter
    WENO, TENO, AdaptiveOrder, MP5, PPM, BVD // families configured by ReconstructionOptions
};
struct ReconstructionOptions {
    int order = 5;                                 // design order of the family
    WenoWeights weights = WenoWeights::JiangShu;   // JiangShu, Mapped, Z, ZPlus
    Limiter limiter = Limiter::None;               // minmod, van Leer, MC, Koren, superbee
    Real teno_cutoff = 0;                          // C_T; 0 picks the published value for the order
    TenoCutoff teno_cutoff_kind = TenoCutoff::Sharp;  // Sharp or Smooth (N.6)
    bool adaptive_cutoff = false;                  // TENO-A: C_T from a local scale sensor
    BoundLimiter bounds = BoundLimiter::None;      // None, MaximumPrinciple, Positivity
    // ...
};
```

`ExtrusionOptions` gains a `ReconstructionOptions recon` member and the
factories gain `ExtrusionScheme::teno(order, ...)`,
`ExtrusionScheme::weno(order, WenoWeights, epsilon, ...)`,
`ExtrusionScheme::limited(Limiter)`, `ExtrusionScheme::mp5()`, ... The
existing presets keep their current numbers exactly (a test). The slot
count `ix_slots` grows from 6 to 8 (offsets `-3..4`) so that seven- and
eight-point stencils fit (WENO7, TENO8); `stencil_width()` reports the
width each scheme needs, and the topology check that exists now rejects
too narrow halos.

## D. Candidate schemes on one-dimensional pencils

All of these run on the existing dimension-split pencils: on rectilinear
grids directly, and on curvilinear grids in reference space (section F.1).
Each entry says what it is, why it is interesting here, and its cost.

### D.1 Other weights on the WENO5 (and WENO3) stencils

- **WENO-M** (Henrick, Aslam and Powers, JCP 2005): maps the JS weights
  towards the linear weights; restores fifth order at critical points.
  More expensive weights, same stencils.
- **WENO-Z** (Borges, Carmona, Costa and Don, JCP 2008): weights
  `d_r (1 + (tau_5 / (eps + beta_r))^p)`; less dissipative than JS and M,
  standard in many codes. WENO3-Z (Don and Borges 2013) for order 3.
- **WENO-Z+** (Acker, Borges and Costa, JCP 2016) and the WENO-Z variants
  with an extra term that raises the weights of less smooth substencils in
  smooth regions; least dissipative of the Z family, more overshoot risk.
- **Scale-invariant weights** (Don, Li, Van Dao and Wang 2022): the
  current domain-mean epsilon already gives invariance; the comparison
  includes their local normalization as an alternative (section G).

### D.2 Targeted ENO (TENO)

- **TENO5, TENO6, TENO8** (Fu, Hu and Adams, JCP 2016 and 2017): candidate
  stencils of increasing width; a smoothness measure `gamma_r =
  (C + tau / (beta_r + eps))^q` normalized to `chi_r` and a **sharp
  cutoff** `delta_r = 0 if chi_r < C_T else 1`; weights are the linear
  weights of the surviving stencils, renormalized. In smooth regions all
  stencils survive and the scheme is exactly the linear (optimal) scheme,
  so dissipation is the linear scheme's; at discontinuities whole
  stencils are dropped (ENO-like). TENO6 and TENO8 include downwind cells,
  so they are less dissipative and must be checked for stability with the
  upwind switch.
- **Adaptive TENO (TENO-A, TENO5-A)** (Fu, Hu and Adams, 2017 to 2019,
  and later variants with scale sensors): the cutoff `C_T` varies with a local scale
  sensor, low dissipation for resolved scales, robust at shocks.
- **Smooth cutoff (new here):** replace the step in `delta_r` by a
  steep sigmoid of `log(chi_r / C_T)`, so the weights are differentiable
  and Newton with the exact Jacobian is possible (section H). Measured
  against the sharp cutoff in the study.

### D.3 Adaptive order and multi-resolution on pencils

- **WENO-AO(5,3)** (Balsara, Garain and Shu, JCP 2016) and **CWENO /
  CWENO-Z** (Levy, Puppo and Russo 1999; Cravero, Puppo, Semplice and
  Visconti 2018): a big stencil polynomial and small stencils with
  positive linear weights that can be chosen freely, so they work on any
  irregular cells without negative weights; they degrade from 5 to 3
  rather than to 1 near discontinuities.
- **WENO-ZQ** (Zhu and Qiu, JCP 2016, "a new type of WENO scheme"): one
  big stencil and two small ones, unequal sizes, simple indicators.
- **One-dimensional multi-resolution WENO** (Zhu and Qiu, JCP 2018):
  nested central stencils `1, 3, 5`, the same idea as the curvilinear
  physical-space default, so rectilinear and physical-space results can
  be compared like for like.
- **WENO7** (Balsara and Shu, JCP 2000), with JS, Z and TENO weights.
  WENO9 needs ten slots and is left out by default (N.3).

### D.4 Central-biased, low-dissipation WENO

- **WENO-CU6** (Hu, Wang and Adams, JCP 2010): six-point stencil with a
  downwind candidate, weights tending to the sixth-order central scheme in
  smooth regions. Interesting next to the energy-conserving centered
  scheme: the comparison shows how much of the upwind dissipation a
  non-oscillatory scheme needs.
- **WENO-SYMBO** (Martín, Taylor, Wu and Weirs, JCP 2006) is left out by
  default: similar aim, optimized weights, harder to keep positive.

### D.5 Limiters (monotonicity and bounds)

- **TVD / MUSCL limited linear reconstruction** (minmod, van Leer, MC,
  Koren, superbee): second order, the classical robust baseline between
  upwind and WENO3, and the natural low-order partner for the curvilinear
  physical-space limiters (F.2).
- **MP5** (Suresh and Huynh, JCP 1997) and **MP-WENO** (Balsara and Shu
  2000): fifth-order linear (or WENO) value clipped into the
  monotonicity-preserving interval built from local curvatures; keeps
  extrema better than TVD.
- **PPM with extremum-preserving limiter** (Colella and Woodward 1984;
  Colella and Sekora, JCP 2008): parabolic reconstruction, a standard in
  transport codes for atmospheric tracers, which matches the advection
  models downstream.
- **Bound-preserving scaling limiter** (Zhang and Shu, JCP 2010 and later):
  for 0-forms (maximum principle) and n-forms (positivity), the reconstructed
  face value is scaled into `[min, max]` of the neighbouring densities (or
  `>= 0`). As an operator option it bounds the face values; the bound on
  the solution then holds under the CFL condition of an SSP Runge–Kutta
  method, which the docs state (the operator does not know the time step).

### D.6 Selection by boundary variation (BVD)

- **BVD** (Sun, Inaba and Xiao, JCP 2016; Deng, Shimizu and Xiao, JCP 2018,
  THINC-BVD and P_n T_m-BVD): at each face, choose between a high-order
  polynomial reconstruction and a THINC (hyperbolic tangent) one by
  minimizing the jump between the left and right face values. Fits the
  extrusion well, since both one-sided values are already computed for the
  smooth upwind switch. Non-polynomial, so the Picard linearization
  freezes the THINC slope (still `lam(v)` after freezing).
- **TENO-THINC** and **WENO-BVD** are variants of the same selection,
  compared if the plain BVD is promising.

### D.7 Left out

- **MOOD** (Clain, Diot and Loubère, JCP 2011): a posteriori detection
  needs the candidate solution after a time step, so it belongs to a time
  integrator, not to the operator.
- **Flux-corrected transport** (Zalesak 1979): the antidiffusive limiter
  needs the time step; same reason.
- **Hermite WENO**: needs derivative degrees of freedom that cochains do
  not have.

These go into `TODO.md` under a time-integration item if wanted (N.1).

## E. Irregular cells, walls and inflow

- **Irregular cells** (dual-uniform and shifted layouts at walls,
  stretched orthogonal maps): every family takes its candidate weights
  from the precomputed per-cell tables (C). Jiang–Shu indicators use the
  cell extents as now. Linear weights of WENO5/WENO7 on strongly
  non-uniform cells can become negative; the adaptive-order and
  multi-resolution families avoid that by construction, and the
  JS/Z/TENO families use the Shi, Hu and Shu (JCP 2002) splitting of
  negative weights where it happens (checked at construction). WENO-Z's
  `tau` on irregular cells uses the indicator of the full stencil
  (consistent to the same order) instead of `|beta_0 - beta_2|`.
- **Walls:** the current rule is kept for every scheme: unusable slots
  remove the candidates that read them and the linear weights of the rest
  are renormalized; TENO does this naturally (the cutoff removes them),
  MP and PPM fall back to one-sided parabolas or to the TVD value. The
  `TODO.md` items on full-order one-sided stencils at outflow and on the
  cut cells of dual-hosted forms are not part of this plan, but the
  framework is where they would plug in.
- **Inflow:** exterior values stay usable only on the upwind side, as now.
  The bound limiters include the inflow data in the local bounds.

## F. Curvilinear grids

### F.1 Reference-space pencils

The extrusion is metric free (curvilinear plan I.1), so every scheme of
section D runs unchanged on the reference grid, with the reference
densities and the reference velocity: structure, Picard Jacobian and
transposes carry over. Two curvilinear questions remain:

- **Indicator density:** the reference density of a smooth physical field
  varies with the Jacobian of the map. On analytic and smooth CG maps that
  variation is smooth and harmless; on vertex (degree-1) grids it jumps
  from cell to cell and can trip the indicators (dropping TENO stencils
  where the field is smooth). Option: compute the indicators (and TENO
  cutoff, MP bounds) on the **physical density proxy** (reference density
  divided by the cell's Jacobian factor) while the reconstruction stays in
  reference space (`IndicatorSpace {Reference, Physical}`, N.10).
- **Uniform-state preservation:** a constant physical n-form advected by a
  discretely divergence-free flux is not steady exactly in reference space
  (its reference density is not constant), only to the order of the
  scheme. The study measures it for every scheme; a limiter must not make
  it worse.

### F.2 Physical-space block stencils

The curvilinear plan provides k-exact least-squares candidates on blocks,
multi-resolution WENO (default) and Dumbser–Käser directional stencils.
This plan adds, on the same stencils:

- **Weight rules on multi-resolution stencils:** Z-type weights for the
  nested stencils and a TENO cutoff over the nested stencils (as in the
  increasingly high-order multi-resolution ENO schemes, Fu and others,
  arXiv:2311.15504), so the physical-space default can be compared with
  its low-dissipation variants.
- **TENO on directional stencils:** the finite-volume TENO of Ji, Fu et
  al. for unstructured meshes (arXiv:2105.02127, J. Comput. Phys. 2021)
  uses sector (directional) candidates like Dumbser–Käser with the TENO
  cutoff, a direct match for the second stencil option.
- **Limited k-exact linear reconstruction** in physical space:
  Barth–Jespersen, Venkatakrishnan and the multi-dimensional limiting
  process (MLP, Park, Yoon and Kim, JCP 2010) on the linear least-squares
  polynomial; the multi-dimensional analogue of D.5 and the robust
  second-order baseline on vertex grids.
- **Bound-preserving scaling limiter** on the physical polynomial at the
  face quadrature points, for 0- and n-forms (D.5).
- **Indicators on mapped cells:** derivatives of the physical polynomial
  integrated over the curved cell with the cell quadrature of the
  curvilinear plan, scaled by the cell size `|cell|^(1/n)`.

## G. Smoothness scale and parameters

- The current domain-mean epsilon (`weno_epsilon * mean (Delta_b rho)^2`)
  is kept for the JS, M and Z weights; Z and Z+ also accept a fixed tiny
  epsilon, because `tau_5` already gives the right behaviour at critical
  points, and the study compares both.
- TENO's cutoff acts on the normalized `chi_r`, which is invariant under
  scaling, so its `C_T` is used with the published values (TENO5 and TENO6
  around `1e-5` and `1e-7`, chosen per order) and exposed; its epsilon uses
  the same domain-mean scale (a fixed `1e-40` as in the papers is not
  scale invariant).
- The study gives the evidence for the open `weno_epsilon` question in
  `TODO.md`: the step overshoot and the coarse-grid order of each weight
  rule at `weno_epsilon` 1 and 0.1.
- Parameters are part of `ReconstructionOptions` and are checked at
  construction (`TypeError` for values out of range, as for the existing
  options).

## H. Linearization, exact Jacobians and adjoints

- **Picard linearization:** every scheme gives `lam(v)`; freezing `lam` at
  the current form gives the linearization that `LieDerivative::jacobian()`
  uses now, so frozen assembly, `apply_frozen`, the matrix-free transposes
  and the mixed operator work for every scheme with no new kernel code.
  `has_exact_jacobian()` stays false for all nonlinear rules.
- **Exact Jacobian** (`TODO.md` item): with the framework the derivative of
  `lam(v) . v` in `v` is `lam + (d lam / d v) . v`, which is mechanical for
  differentiable rules (JS, M, Z, Z+, adaptive order, multi-resolution,
  smooth-cutoff TENO). Sharp TENO, MP, TVD and BVD are piecewise smooth; the
  derivative of their active branch is a valid generalized Jacobian, but
  Newton can chatter at switches. The plan offers the exact Jacobian for
  the differentiable rules as its own step (M.8, N.7), with its adjoint
  (transposed scatter kernel, per `AGENTS.md`).
- **Contract:** every new scheme goes through `check_nonlinear_contract`
  in `tests/test_contract.cpp` and the Python mirror.

## I. What the order of the rest of the operator allows

Measured orders above five are limited elsewhere, and the study must not
blame the reconstruction for that:

- the fourth-order average of `u^b a_b` over the target caps the order at
  four for `k >= 2` with velocity orders 4 and 6 (`TODO.md`, interior
  product refinements); WENO7, TENO6, TENO8 and WENO-CU6 show their order
  only for `k <= 1`, or for `k >= 2` with a constant velocity, until the
  sixth-order product correction is in;
- the fiber term of bundle-valued forms is second order;
- outflow and cut-cell closures are below full order.

The study therefore separates the **spectral properties** (dissipation
and dispersion, which do not depend on these caps) from the measured
orders, and lists the sixth-order product correction as a prerequisite for
orders above five (N.12).

## J. The comparison study

A study driver, `tests/extrusion_study.cpp` (built like
`interior_convergence`, not run in CI), and scripts and results in
`tools/studies/extrusion-reconstructions/` with a `FINDINGS.md`, like the
wall-closure study. It runs every scheme on:

1. **Order on smooth data:** `interior_convergence` gains the new schemes
   (`--recon name[:options]`), plus a test at critical points
   (`sin(pi x - sin(pi x)/pi)`, Henrick et al.), 1D to 3D, `k = 0..n`, both
   orientations, periodic and both bounded layouts.
2. **Spectral properties:** the approximate dispersion relation (Pirozzoli,
   JCP 2006) of each scheme, from the operator applied to Fourier modes
   with small amplitude on a periodic 1D grid: modified wavenumber, real
   part (dissipation) and imaginary part (dispersion).
3. **Discontinuities in 1D:** Jiang–Shu's combination (Gaussian, square
   wave, triangle, ellipse) advected for 1 and 10 periods with SSP-RK3 at
   fixed CFL: L1 error, overshoot and undershoot, total variation
   increase, number of new extrema.
4. **2D transport:** solid-body rotation of LeVeque's slotted cylinder,
   cone and hump (Zalesak 1979; LeVeque 1996), and the reversible
   deformational flows of Nair and Lauritzen (JCP 2010), which return the
   field to its initial state: L1/L2/Linf, bounds, filament preservation
   (their mixing diagnostics), for 0-forms and 2-forms (density), and the
   Lie advection of a 1-form (MMP+09 style) to see the effect of the
   mixing components.
5. **3D:** one deformational flow at coarse resolution (cost).
6. **Implicit stepping:** implicit midpoint with Picard and, where it
   exists, Newton with the exact Jacobian: nonlinear iterations per step
   and robustness at large CFL.
7. **Curvilinear:** the same 2D cases on the polar annulus (analytic), a
   wavy CG degree-2 map and a randomly perturbed vertex grid, in reference
   and physical space, with both indicator spaces (F.1), plus the
   uniform-state preservation test.
8. **Cost:** time per apply and per frozen assembly on the OpenMP backend
   (GPU when the GPU item of `TODO.md` is done), relative to WENO5-JS.

The results feed the docs (L) and the recommendation of defaults (N.4).

## K. Tests

Per scheme, in the pull request that adds it:

- design order on smooth periodic data in 1D–3D for `k = 0..n` at small
  grids (unit test, like the existing WENO rate tests), on both bounded
  layouts where it applies;
- the presets `WENO3`/`WENO5` reproduce the current numbers bit for bit
  after the framework refactor;
- structure: `d L = L d`, conservation of n-forms, `L_X f = i_X df` for
  0-forms, all to round-off;
- Picard Jacobian applied to `alpha` gives `L_X alpha` (no inflow data);
  `check_nonlinear_contract`;
- non-oscillation: `Advection.WenoIsNonOscillatory` becomes a table over
  schemes with a bound per scheme on the step overshoot;
- bound limiters: min/max of a 0-form and positivity of an n-form are kept
  under SSP-RK3 at the documented CFL in 1D and 2D;
- irregular cells: rates on dual-uniform and shifted layouts, no negative
  weights left after splitting;
- curvilinear: reference and physical space agree with the rectilinear
  result on a rectilinear map; rates on an analytic map;
- 1, 2 and 4 ranks, grids of at least 4 cells per axis, as `AGENTS.md`
  requires.

## L. Documentation

In each pull request, as `AGENTS.md` asks: `products.rst` gets a section
on reconstructions with a subsection per family (definition, parameters,
measured orders, overshoot, the spectral plot from J.2 drawn in
`docs/user-guide/figures/make_figures.py`, short C++ and Python examples),
and at the end a comparison table with recommendations per use
(smooth flows, discontinuous tracers, positive densities, implicit
stepping, curvilinear vertex grids). Doxygen and NumPy docstrings on
`ReconstructionOptions` and the factories, `testing.rst` for the new
tests and the study driver, README status list, `TODO.md`.

## M. Order of work

Each step is its own pull request on a new branch, run on Chris's go, and
each adds its schemes to the study and records results in
`tools/studies/extrusion-reconstructions/FINDINGS.md`:

1. **Framework:** `ReconstructionOptions`, the split of section C,
   precomputed irregular-cell tables, eight slots, presets bit-identical,
   Python, the study driver skeleton with benchmarks J.1–J.3 for the
   existing schemes (the baseline).
2. **WENO weights:** WENO-M, WENO-Z, WENO-Z+, WENO3-Z; epsilon options
   (G); spectral plots.
3. **TENO:** TENO5, TENO6, TENO8, adaptive cutoff, smooth cutoff; WENO-CU6.
4. **Adaptive order and multi-resolution on pencils:** WENO-AO(5,3),
   CWENO-Z, WENO-ZQ, 1D multi-resolution WENO, WENO7 (JS, Z, TENO
   weights).
5. **Limiters:** TVD limited linear, MP5 and MP-WENO, extremum-preserving
   PPM, the bound-preserving scaling limiter for 0- and n-forms; 2D
   benchmarks J.4.
6. **BVD:** THINC-BVD with the best polynomial schemes from steps 2–5.
7. **Curvilinear:** reference-space indicator option and uniform-state test
   (F.1); physical-space weight rules on multi-resolution and directional
   stencils, TENO on directional stencils, limited k-exact linear with
   BJ/Venkatakrishnan/MLP, physical bound limiter (F.2); benchmarks J.7.
8. **Exact Jacobian** for the differentiable rules and its adjoint (H),
   implicit benchmarks J.6 (optional, N.7).
9. **Conclusions:** the comparison table and recommendations in the docs,
   chosen defaults (N.4), schemes that bring nothing removed or kept (N.2);
   delete this file and update `TODO.md`.

Steps 2–6 are independent once step 1 is in; step 7 needs the curvilinear
plan; step 8 needs step 1 and the rules it differentiates.

## N. Open questions and suggested defaults

1. **Scope.** Suggested: all families of section D except MOOD, FCT and
   Hermite WENO (D.7), which need a time step or extra degrees of freedom;
   list those in `TODO.md` under a time-integration item.
2. **Do all explored schemes stay in the library?** Suggested: every scheme
   is implemented in the library behind the framework, fully documented
   as `AGENTS.md` requires; in step 9 schemes that are dominated in every
   benchmark (for example WENO-M if WENO-Z is better everywhere) are
   removed rather than kept as clutter, with their results kept in
   `FINDINGS.md`. Alternative: keep everything.
3. **Widest stencil.** Suggested: eight slots (WENO7, TENO8), no WENO9 (ten
   slots, a wider halo for every scheme's kernel arrays, and orders above
   five are capped elsewhere, section I).
4. **Defaults.** Suggested: no default changes until step 9: `Centered`
   stays the default reconstruction and `ExtrusionScheme::weno(5)` stays
   Jiang–Shu, so results do not change silently; step 9 proposes new
   defaults (for example WENO-Z or TENO5 for `weno()`) from the evidence,
   for Chris to decide.
5. **Parameters.** Suggested: published values (TENO `C_T`, `q = 6`,
   `C = 1`; Z `p = 2`; AO linear weights as in Balsara et al.), all exposed in `ReconstructionOptions`, epsilon scaled
   as now (G).
6. **Smooth TENO cutoff.** Suggested: yes, as an option
   (`TenoCutoff::Smooth`), sharp by default; it exists for Newton.
7. **Exact Jacobian in this plan.** Suggested: yes, as step 8, for the
   differentiable rules only; it closes the existing `TODO.md` item.
   Alternative: leave it in `TODO.md`.
8. **Bound limiter semantics.** Suggested: an operator option that bounds
   the face values (D.5), with the solution bound documented as holding
   under the SSP CFL condition, not enforced by the operator.
9. **Which degrees get bound limiting.** Suggested: the oscillation
   limiters (TVD, MP, PPM, TENO, BVD) for every degree; bound-preserving
   claims and tests only for 0-forms (maximum principle) and n-forms
   (positivity).
10. **Indicator space on curvilinear grids.** Suggested:
    `IndicatorSpace::Reference` on analytic and smooth CG maps, `Physical`
    on vertex grids, matching the reconstruction-space default of the
    curvilinear plan; user can override.
11. **Where results live.** Suggested: `tools/studies/extrusion-reconstructions/`
    (driver output, scripts, `FINDINGS.md`) plus the comparison table in
    `products.rst`; large output files go to the project files, not the
    repository.
12. **Sixth-order product correction.** Suggested: not part of this plan;
    the study measures orders above five only where the cap does not
    apply (section I). Alternative: add it to step 3, so TENO6/8 and
    WENO-CU6 can show their order for every degree.
13. **Time integration in the study.** Suggested: the study driver has its
    own SSP-RK3 and implicit-midpoint loops (like `test_advection.cpp`), no
    new library time-stepping API.
14. **BVD and THINC.** Suggested: include them (step 6); THINC is not
    polynomial, so its Picard linearization freezes the THINC slope.
15. **Operators that get the new schemes.** Suggested: everything built on
    `ExtrusionScheme` (`InteriorProduct`, `LieDerivative`,
    `DensityWeightedVelocity` users, the advected density option) gets
    them automatically; `SkewLieDerivative` stays centered-only, as now.
16. **Physical-space limited linear reconstruction.** Suggested: include
    Barth–Jespersen, Venkatakrishnan and MLP (F.2) as the robust
    second-order baseline on vertex grids.
