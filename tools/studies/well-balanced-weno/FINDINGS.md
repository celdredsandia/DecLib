# Well-balanced reconstruction study: findings

Study of reference states (`ReferenceState`, `LieOptions::reference`) for
the extrusion reconstructions. Driver: `tests/well_balanced_study.cpp`
(`build/tests/declib_well_balanced_study`, one rank, Release build).
Results in `results/`, one directory per section.

## 1. Offset references on shallow water (`run_offset.sh`, `results/offset/`)

Velocity form of shallow water on `GridMapping::twisted_on_primal()`,
periodic `[0, 2]` (times `[0, 1]` in 2D) with `N` cells per unit length:
`h_t = -d i_V h`, `u_t = -d(g(*h + b) + K)`, `V = *u`,
`K = 1/2 *(u ^ *u)` with the adjoint cup product, SSP-RK3 at CFL 0.4.
`u_t = -d B` keeps `du = 0`, so the rotational term is zero for these
states and left out. With a reference the mass flux reconstructs
`h - h_ref`, `h_ref = *(1 - b)` (the star from 0-forms of the depth at
the cell centres). Bathymetries: LeVeque's cosine bump (a Gaussian ridge
in 2D), a step of 0.25 on `1.4 < x < 1.6`, and a rough square wave
(0.1 plus or minus 0.05, period 0.04) on `1.3 < x < 1.7`.

**Lakes at rest** (`lake-*.txt`). With the cells set from the centre
values (`h = *(1 - b)`, a discrete equilibrium) the residual `|u_t|` is
zero or `2e-15` and the state stays at rest to round-off up to `T`, for
every rule, with and without a reference, 1D and 2D, every bathymetry.
With the cells set by the de Rham map of the continuous depth the
residual is `O(h^2)` and the same for every rule (bump, 1D:
`3.8e-2`, `9.9e-3`, `2.5e-3` at N = 50, 100, 200); the rule only changes
the spurious motion that follows by a few percent (2D bump, N = 25:
`|u|` at `T` from `7.4e-3` centered to `9.5e-3` upwind; with a
reference every rule gives the centered `7.4e-3`). The step and the
rough wave in 1D have their edges on cell edges, where the de Rham map
equals the centre values, so they are at rest either way. This is the
one-density case of the theory page: balance comes from the cells, not
the reconstruction, and needs no reference.

**Smooth pulse** (`pulse-1d-*-smooth-*.txt`: surface `1 + 1e-3` times a
Gaussian of width 0.05 at `x = 1.15`, t = 0.2, L1 error of the surface
over the amplitude against WENO5-Z with a reference on a grid 8 times
finer):

| Bathymetry | Rule | N = 50 | N = 100 | N = 200 |
|---|---|---|---|---|
| step | every rule, no reference | 1.74e-2 | 4.96e-3 | 1.43e-3 |
| step | every rule, reference | 1.60e-2 | 4.28e-3 | 1.08e-3 |
| rough | WENO5, no reference | 1.56e-2 | 4.76e-3 | 1.45e-3 |
| rough | TENO6, no reference | 1.54e-2 | 4.62e-3 | 1.43e-3 |
| rough | every rule, reference | 1.53e-2 | 4.41e-3 | 1.11e-3 |
| bump | upwind, no reference | 1.77e-2 | 5.10e-3 | 1.52e-3 |
| bump | WENO5, no reference | 1.64e-2 | 4.24e-3 | 1.08e-3 |
| bump | every rule, reference | 1.62e-2 | 4.19e-3 | 1.07e-3 |

- The error converges at second order with a reference (rates 1.9 and
  2.0 over the step) and more slowly without one (1.8): over a step or a
  rough bottom the rule reconstructs the background depth with
  upwind-biased face values at the bottom's edges, an `O(1)` error in
  the face value times a velocity of the size of the perturbation, so an
  error of the size of the signal at those faces. With a reference the
  background's face values are centered and single valued, and the
  error drops by 8%, 14% and 25% at N = 50, 100, 200 over the step
  (rough, WENO5: 2%, 7%, 23%).
- With a reference every rule gives the same error to three digits. The
  deviation's face value enters the mass flux times the velocity, so for
  a small perturbation its effect is second order in the amplitude;
  what remains is the second-order error of the model (the centered
  gradient and the second-order velocity interpolation), the same for
  every rule. Rules matter again for large perturbations and for
  transport of tracers, which the later cases of the study cover.
- Over the smooth bump WENO5 without a reference is already within 1% of
  the referenced result; upwind is not (its background face values are
  first order), and with a reference upwind gives the WENO5 result.
- 2D (`pulse-2d-*`, N = 25, fine grid 4 times finer): over the step the
  reference lowers the L1 error by 3.3% for every rule; over the Gaussian
  ridge by 1.7% for WENO5 and TENO6, while upwind gains 0.2%: at this
  resolution the error is mostly the model's.

**LeVeque's top hat** (`pulse-1d-*-hat-*.txt`: surface `1 + eps` on
`1.1 < x < 1.2`). Small (`eps = 1e-3`): the error, 2.9% of the amplitude
in L1 and 35% in max norm, is the dispersion of the jump by the centered
gradient of the velocity equation, the same for every rule; the
reference lowers it by 1% to 2%. Large (`eps = 0.2`, nonlinear): the
higher-order rules oscillate more at the jumps (total variation 2.2 to
2.7 times the fine one for WENO5 and TENO6 against 1.6 for upwind) and
the reference lowers the L1 error by 1% to 13% (WENO3 over the rough
bottom). The velocity form with a centered gradient has no dissipation
in the velocity equation, so it is the wrong model for jumps whatever the
reconstruction; the top hat is reported for comparison with the
literature only.

**Cost** (`cost-*.txt`, seconds per apply of `i_V h`). The reference adds
one centered interior product and a vector update: 1.7 to 2.1 times the
plain cost in 1D (N = 400), 1.3 to 2.5 in 2D (64 by 128, noisy), where the
lighter rules pay most. A fused kernel (one pass reading `w` and adding
`r_f`) would remove most of it; it is left to the last step of the plan,
if the cost matters.

## 2. Ratio references and supplied faces (`run_ratio.sh`, `results/ratio/`)

Options compared in every table: `none` (plain rule on the second
density), `mr` (the rule on the ratio with the density as carrier, a
limited `MixingRatio` without a reference), `ratio` (ratio reference with
centered faces: the face ratio of the reference is the quotient of the
centered face densities) and `secant` (ratio reference with supplied
faces `s_f = -dB_h / dB_S`, the secant of the rest state). Cells are set
from centre values (`centre`, a discrete equilibrium for one density) or
by the de Rham map (`deRham`).

**Thermal lakes at rest, collocated Lie-Poisson form** (`thermal-lp-*`,
2D periodic, `|R| / max term`, the form GEMINA-DEC uses):
- Lake a (uniform buoyancy, flat surface over a bump) is balanced from
  centre values by every rule with every option (1e-14); de Rham cells
  give 1.2e-2 whatever the rule, except with the secant (1e-14).
- Lake b (buoyancy varying, flat bottom): centered, or any rule with a
  centered ratio reference, is exact; WENO5 alone 2.5e-3, 6.8e-4, 1.7e-4
  at N = 16, 32, 64 (second order), upwind first order (1.9e-2 at 32).
- Lake c (both vary): only the secant is exact. The centered ratio
  reference is second order (8.2e-4, 2.3e-4, 5.9e-5); WENO5 alone
  4.7e-3, 1.4e-3, 3.6e-4.
- The secant also balances de Rham cells (1e-14): it makes the discrete
  balance condition hold on every face whatever the cells, so it is the
  answer to the GEMINA-DEC report for all three lakes.

**Thermal lakes, 1D velocity form** (`thermal-{a,b,c}-*`, T = 0.5). Lake
c from centre values, N = 200: `|u|(T)` 1.5e-4 to 3.4e-4 for every rule
and option except the secant (about 4e-14; 2e-11 from de Rham cells).
Lake a is balanced by the cells alone (velocity form), lake b as in 2D.

**Smooth surface pulse over lake c** (`thermal-pulse-c-*`, eps = 1e-3,
L1 error / eps against a 4 times finer run). WENO5 at N = 100, 200, 400:
none 8.9e-2, 2.1e-2, 5.3e-3; centered ratio 7.0e-2, 1.8e-2, 4.4e-3;
secant 4.5e-3, 1.15e-3, 2.9e-4 (the error of the pulse alone, second
order from the centered gradient). Upwind without a reference does not
converge (about 6e-2 at every N); with the secant it gives 1.9e-3 at 200.
With a centered ratio reference every rule gives the same error (1.77e-2
at 200), the error of the centered background. Over lake a every option
gives the same numbers (WENO5 4.0e-3, 1.0e-3, 2.6e-4): one buoyancy needs
no reference.

**Hydrostatic columns of an ideal gas** (`column-*`, 1D with walls,
`|R| / |gravity term|`, 5 cells from each wall masked; densities rho and
S = rho s with s = cp ln(theta / 250)):
- Isentropic (s uniform): balanced from centre values (1e-13) by every
  rule; the de Rham cells give 7e-7 except with the secant.
- Isothermal: balanced from centre values (5e-14). De Rham cells give
  3e-6 even with the secant (2.75e-6 at N = 100): dB_S nearly vanishes on
  some faces while dB_rho does not, so `-dB_rho / dB_S` is not the ratio
  of anything and the supplied face values cannot repair the cells. Build
  the cells from centre values in that case.
- Stable (constant buoyancy frequency): centered 6.9e-6, 1.7e-6, 4.2e-7
  at N = 50, 100, 200; WENO5 alone 2.0e-6, 4.8e-7, 1.2e-7 (second order);
  a centered ratio reference brings every rule to the centered numbers,
  worse than WENO5 alone. Secant: 1e-17.
- Two lapse rates with a kink: first order (centered 1.4e-4, 6.8e-5,
  3.4e-5; WENO5 8.9e-5, 4.2e-5, 2.0e-5); secant 1e-17.

**What this says.** The centered ratio reference removes exactly the
part of the residual that comes from the rule (lake b, and its share of
lake c), but its face ratio is a second-order quotient, so the remaining
residual is second order and the same for every rule; where the plain
high-order rule is already better than that (stable columns), the
centered reference makes things worse. The supplied secant balances
every rest state to round-off for every rule and at every resolution,
and the pulse error drops by a factor of 18 at N = 200; it needs the rest
state's B, which a model has. Upwind is first order in every unbalanced
case and is usable only with a reference.

**Blocks.** The block (MR-WENO) weights are not scale invariant (the
indicator ratio tau / (beta + eps) has degree 2), so on blocks the
ratio family `alpha = c rho` is reproduced only for c = 0; the pencil
rules reproduce it for every c (`WellBalanced.RatioFamilyIsExact`).

**Cost** (`ratio-cost-2d.txt`, 2D N = 64, apply of `i_V S`): a ratio
reference costs 2.0 times the plain apply (centered or supplied faces
alike) and about 1.2 times a limited mixing ratio (1.7 times plain).

## 3. Order of the reference faces (`run_faces.sh`, `results/faces/`)

Linear transport `alpha_t = -d i_X alpha` on [0, 1] (periodic) with the
steady velocity `u = 1 + 0.5 sin(2 pi x)`, `alpha = alpha_ref + 0.1 p`
(`alpha_ref = 2 + sin(2 pi x) + 0.3 cos(4 pi x)`, `p = sin(6 pi x +
0.4)`), up to t = 0.25 with RK4 (dt = h / 20), against the exact cell
integrals from the characteristics. The solution moves away from the
stored reference, so the reference's own transport, carried with its
centered face values of order `face_order`, is part of every step: the
setting of a balanced state in motion. Density errors over delta.

L1 errors at N = 32, 64, 128, 256 and the rate 128 -> 256:

| rule | faces | 32 | 64 | 128 | 256 | rate |
|---|---|---|---|---|---|---|
| WENO5 | none | 5.6e-2 | 3.2e-3 | 1.2e-4 | 3.8e-6 | 4.97 |
| WENO5 | 2 | 1.0e-1 | 2.0e-2 | 4.8e-3 | 1.2e-3 | 2.01 |
| WENO5 | 4 | 5.4e-2 | 3.0e-3 | 1.2e-4 | 4.0e-6 | 4.90 |
| WENO5 | 6 | 5.4e-2 | 3.0e-3 | 1.2e-4 | 3.8e-6 | 4.95 |
| TENO6 | none | 2.0e-2 | 4.3e-4 | 7.6e-6 | 1.2e-7 | 5.97 |
| TENO6 | 4 | 2.1e-2 | 5.1e-4 | 1.4e-5 | 6.5e-7 | 4.40 |
| TENO6 | 6 | 2.0e-2 | 4.3e-4 | 7.6e-6 | 1.2e-7 | 5.97 |
| WENO7-Z | none | 1.2e-2 | 1.7e-4 | 1.5e-6 | 1.3e-8 | 6.94 |
| WENO7-Z | 4 | 1.3e-2 | 2.6e-4 | 1.0e-5 | 6.2e-7 | 4.07 |
| WENO7-Z | 6 | 1.1e-2 | 1.7e-4 | 1.6e-6 | 1.3e-8 | 6.93 |
| centered4 | none | 6.9e-2 | 4.6e-3 | 3.1e-4 | 1.9e-5 | 3.99 |
| centered6 | none | 2.0e-2 | 4.3e-4 | 7.6e-6 | 1.2e-7 | 5.97 |

- Face order 2 caps every rule at second order: the same error
  (1.18e-3 at 256 cells) for every rule but upwind and WENO3, 300 times
  the WENO5 error without a reference.
- Face order 4 restores WENO5 (and WENO5-Z) to within 6% of the error
  without a reference; the sixth- and seventh-order rules get fourth order.
- Face order 6 gives the errors without a reference to two or three digits
  for every rule (WENO7-Z too: the sixth-order face error has a small
  constant here).
- TENO6 in smooth regions is the linear scheme of its big stencil, the
  six cells around the face, which is the centered reconstruction of order
  6: TENO6 and centered6 give the same numbers, and TENO6 with face order 6
  equals TENO6 without a reference.
- Upwind and WENO3 do not care (their own error dominates); with a
  reference upwind is 8% better.
- The centered rules are linear, so a reference of their own order changes
  nothing (centered4 with face order 4 equals centered4 alone).

Recommendation: with a reference installed for balance, use `face_order`
6, or at least the order of the rule; it costs a wider halo
(`stencil_width` 3) and nothing per face beyond the second interior
product. Order 2 stays the default (N.3) so that the step-1 numbers do
not change.

## 4. Limiters with a reference (`run_limiters.sh`, `results/limiters/`)

The limiters bound the face value of the total and blend toward a balanced
low-order value (plan section F): `FaceBound::Positive` with an offset
reference blends toward `clamp(r_f + w_u, 0, kappa a_u)` (with
`alpha_ref = -b` the hydrostatic reconstruction of Audusse et al.), and
finite bounds of a ratio reference clip the ratio toward
`sigma_ref,f + sigma_u - sigma_ref,u` where that is admissible. Both run in
the kernel: the limited face value is frozen weights over the deviation
plus a constant per face, one pass instead of two interior products.

### 4.1 Near-dry shore (`shore`)

Shallow water in the velocity form of section 1, 1D, periodic [0, 2],
around the island `b = 1.25 exp(-((x - 1.5) / 0.15)^2)` (dry where
`b > 1`). Cells are dry for the momentum below a depth of 1e-4: an edge
between two dry cells, or between a dry cell and a wet one whose surface is
below the dry cell's bottom, carries no flow; every other edge has
`u_t = -d B` (a wet/dry switch in the driver; the library has none). SSP-RK3
with CFL 0.2 on `|u| + sqrt(g h)`, to t = 0.4. Variants of each rule: plain,
`+pos` (the bound), `+ref` and `+ref6` (the reference -b with centered faces
of order 2 and 6), and both. Errors are L1 depth errors against WENO5-Z
with the bound on a grid 4 times finer.

- **Lake at rest around the island** (surface 1, dry island): every rule and
  variant stays at rest, `max(|u|, |eta - 1|) <= 1.1e-13` at t = 0.4, depth
  never negative. The face rule keeps the lake at rest up to the dry faces;
  in this velocity form the wet/dry switch does that part.
- **A hump of 0.2 on 0.9 < x < 1.1 running up the island:**

| rule | plain | +pos | +ref | +ref+pos | +ref6 | +ref6+pos |
|---|---|---|---|---|---|---|
| min h, N = 100 | | | | | | |
| upwind | 0 | 0 | -1.8e-2 | 0 | -1.3e-2 | 0 |
| WENO3 | -3.6 | -1e-20 | -3.6e-2 | -4e-19 | -4.2e-1 | -5e-18 |
| WENO5 | -3.1e-1 | -2e-20 | blows up | -7e-21 | blows up | -4e-18 |
| WENO5-Z | -4.2e-1 | -4e-21 | blows up | -2e-21 | blows up | -1e-17 |
| L1, N = 50 / 100 | | | | | | |
| upwind | 7.0e-2 / 5.2e-2 | same | 5.7e-2 / 5.8e-2 | 5.2e-2 / 3.4e-2 | 5.7e-2 / 5.8e-2 | 5.1e-2 / 4.2e-2 |
| WENO3 | 7.8e-2 / 8.6e-1 | 3.6e-2 / 3.7e-2 | 5.6e-2 / 5.9e-2 | 5.2e-2 / 3.5e-2 | 5.6e-2 / 7.7e-2 | 5.3e-2 / 3.8e-2 |
| WENO5 | blows up / 5.3e-2 | 4.0e-2 / 3.8e-2 | blows up | 5.1e-2 / 4.6e-2 | blows up | 5.0e-2 / 4.4e-2 |
| WENO5-Z | 1.4e-1 / 9.0e-2 | 3.4e-2 / 4.2e-2 | blows up | 4.9e-2 / 4.8e-2 | blows up | 5.6e-2 / 4.5e-2 |

- With the bound the depth stays nonnegative (to round-off, 1e-17 of a
  unit depth) for every rule, with and without the reference; mass is
  conserved to 5e-14.
- Without the bound every upwind-biased rule makes negative depths at the
  shore; WENO5 with a reference and no bound blows up (negative depths of
  order 10 within the run). The reference makes the unbounded case worse:
  `r_f + w_u` is not bounded by the upwind cell even for the upwind rule
  (-1.8e-2), which is why the upwind rule is limited too with a reference.
- The errors do not converge between 50 and 100 cells: the shoreline (a
  sub-cell front handled by the switch) dominates. With the bound, the
  reference changes the error by -35% (upwind) to +44% (the fine solution
  has no reference); face order 6 is not better than 2 here. In the velocity form
  the lake at rest does not need the reference (section 1), so on this
  case the bound is what matters, with or without the reference; the
  reference earns its place where a rest state is balanced by its face
  values (sections 2 and 3) and now keeps its bound there.

### 4.2 Bounded ratio (`bounded-ratio`)

Linear transport with velocity 1 on the periodic [0, 2] for one period
(exact solution: the initial state) of a carrier `rho` (1 on 0.6 < x < 1.4
with tanh edges of width 0.05, 1e-8 elsewhere) and `s = sigma rho` with
`sigma = sigma_ref + 0.5` on 0.9 < x < 1.0 and the smooth reference ratio
`sigma_ref = 1.5 + 0.5 sin(pi x)`; SSP-RK3, dt = 0.2 h. Bounds [1, 2.5].
Options: `mr` (MixingRatio with the bounds, no reference, Local), `ref`
(centered ratio reference, unbounded), `ref-local`, `ref-relaxed`,
`ref-global` (the reference with the bounds). Largest excursion of sigma
outside the bounds (cells with rho > 1e-4, every stage) and L1 errors of
`s` and of `sigma`.

| rule | option | excursion N = 100 / 200 / 400 | L1 sigma 100 | 200 | 400 |
|---|---|---|---|---|---|
| WENO3 | mr | 0 / 0 / 0 | 3.6e-2 | 1.8e-2 | 1.13e-2 |
| WENO3 | ref | 0.60 / 4.3e-3 / 9.2e-4 | 1.4e-1 | 2.1e-2 | 1.16e-2 |
| WENO3 | ref-local | 0 | 3.9e-2 | 2.0e-2 | 1.19e-2 |
| WENO3 | ref-relaxed | 0 | 6.9e-2 | 2.0e-2 | 1.16e-2 |
| WENO5 | mr | 0 | 1.9e-2 | 1.02e-2 | 5.58e-3 |
| WENO5 | ref | 1.8e-2 / 4.6e-3 / 1.2e-3 | 1.7e-2 | 9.26e-3 | 5.26e-3 |
| WENO5 | ref-local | 0 | 2.3e-2 | 1.12e-2 | 5.84e-3 |
| WENO5 | ref-relaxed | 0 | 1.8e-2 | 9.50e-3 | 5.31e-3 |
| WENO5 | ref-global | 0 (3e-16) | 1.9e-2 | 9.58e-3 | 5.31e-3 |
| WENO5-Z | mr | 0 | 1.9e-2 | 9.86e-3 | 5.26e-3 |
| WENO5-Z | ref | 1.8e-2 / 4.6e-3 / 1.2e-3 | 1.5e-2 | 8.52e-3 | 4.81e-3 |
| WENO5-Z | ref-relaxed | 0 | 1.7e-2 | 8.77e-3 | 4.86e-3 |

- The unbounded ratio reference leaves the bounds at the jump (by 0.6 for
  WENO3 at 100 cells, 1.2e-3 for WENO5 at 400 cells); with bounds every
  `RatioBounds` keeps them to round-off.
- Relaxed and global bounds keep the accuracy of the unbounded reference
  (within 1-3% at 400 cells), better than the mixing ratio without a
  reference (5-8% smaller sigma errors for WENO5 and WENO5-Z at 400
  cells). Local bounds clip at the jump's plateau and the extrema of
  `sigma`: 2-11% larger errors than the unbounded reference at 400 cells.
- The upwind rule keeps the bounds without a limiter, with or without the
  reference (the upwind ratio is a convex combination); limited, its
  error drops 11% (local clipping of the reference's face ratio toward
  the upwind one).

Recommendation: with a ratio reference that must stay in bounds use
`RatioBounds::Relaxed` (or `Global` when the bounds are the invariant
domain only): balance where the reference is monotone or global, bounds
everywhere, and the unbounded reference's accuracy. On shallow water with
dry land use `FaceBound::Positive`; the reference -b then gives the
hydrostatic face depths, and the bound keeps them nonnegative.

## 5. Mapped grids (`run_mapped.sh`, `results/mapped/`)

On a mapped geometry the kernel reconstructs in reference space: the cell
density is `a / |c_hat|` (reference measures) and the face value is
multiplied by the reference flux `F / (|f_hat| det J_f)`. A physically
uniform state `a = s |c|` then has reference densities `s det J` that vary
from cell to cell, and the divergence of its flux under a divergence-free
`F` is not zero: every upwind-biased rule loses it (the free-stream problem
of section 7 of the extrusion study). The geometric carrier
(`ExtrusionOptions::geometric_carrier`, scalar n-forms) divides by the
physical cell integrals of 1 instead and multiplies by the physical flux
(`F` itself for flux velocities, `adj J X` for vector velocities), so the
face value is `sigma_f F` with `sigma` the physical density: a uniform
`sigma` gives `sigma F` on every face and `d(sigma F) = sigma dF = 0` for
every rule, stencil and bound. On rectilinear grids it changes nothing
(bitwise, `GeometricCarrier.RectilinearUnchanged`).

### 5.1 Uniform states and transport (`uniform`)

2D, N x N cells, three grids: `perturbed` (the analytic periodic map
`x_a = xi_a + 0.1 sin(2 pi xi_1) sin(2 pi xi_2)`), `polynomial1` (its degree-1 interpolant: det J jumps across
cells) and `terrain` (the terrain-following map
`z = eta + b(x) (1 - eta / H)` over the mountain `b = 0.25 exp(-(sin(pi (x
- 1/2)) / 0.15)^2)`, walls at the ground and the lid). Residual
`max |d i_F a| / max |i_F a|` of `a = 1.3 x` the cell integrals of 1 under
`F = d psi`; on the periodic grids transport of a smooth bump of physical
density by the velocity (1, 1/2) for one period (SSP-RK3, CFL 0.2): L1
error of the physical density, and the drift `max |sigma - 1.3|` of the
uniform state under the same flux.

| grid / rule | res ref, N = 32 / 64 | res geo | L1 ref, N = 64 | L1 geo | drift ref | drift geo |
|---|---|---|---|---|---|---|
| perturbed upwind | 2.2e-2 / 5.4e-3 | 4e-16 | 1.83e-2 | 6.01e-3 | 5.1e-2 | 9e-16 |
| perturbed WENO3 | 1.5e-3 / 1.1e-4 | 6e-16 | 3.10e-3 | 3.78e-3 | 7.4e-4 | 4e-15 |
| perturbed WENO5 | 3.3e-4 / 4.0e-5 | 4e-16 | 1.44e-3 | 1.52e-3 | 2.4e-4 | 7e-15 |
| perturbed WENO5-Z (eps 1e-40) | 3.2e-4 / 4.0e-5 | 6e-16 | 9.56e-4 | 9.98e-4 | 2.3e-4 | 6e-15 |
| perturbed TENO6 | 3.2e-4 / 4.0e-5 | 6e-16 | 8.58e-3 | 1.36e-3 | 3.2e-4 | 3e-14 |
| perturbed MC | 3.9e-4 / 4.4e-5 | 4e-16 | 3.52e-3 | 2.62e-3 | 1.2e-2 | 1e-15 |
| perturbed MP5 | 3.2e-4 / 4.0e-5 | 7e-16 | 9.90e-4 | 6.47e-4 | 2.3e-4 | 2e-15 |
| perturbed PPM | 3.3e-4 / 4.0e-5 | 4e-16 | 6.20e-3 | 1.09e-3 | 4.8e-3 | 9e-16 |
| polynomial1 WENO5 | 4.3e-6 / 6.7e-8 | 7e-16 | 1.43e-3 | 1.52e-3 | 1.4e-7 | 7e-15 |
| polynomial1 TENO6 | 1e-14 / 2e-14 | 5e-16 | 8.50e-3 | 1.36e-3 | 4e-9 | 3e-14 |
| polynomial1 MC | 6.7e-4 / 8.2e-5 | 4e-16 | 3.55e-3 | 2.62e-3 | 1.2e-2 | 1e-15 |
| terrain upwind / MC / PPM | 3.7e-2 / 1.1e-2 (PPM 6.1e-3) | 3e-16 | | | | |
| terrain WENO5 | 6.8e-3 / 8.8e-4 | 5e-16 | | | | |
| terrain WENO5-Z / MP5 | 5.9e-3 / 2.3e-4 | 4e-16 | | | | |
| terrain TENO6 | 3.8e-3 / 8.5e-5 | 5e-16 | | | | |

(All rows in `results/mapped/uniform-{32,64}.txt`.)

- With the geometric carrier the uniform state is kept to round-off by
  every rule on every grid, also during transport (drift 1e-15 to 3e-14).
  Without it the residual is a truncation error: second order for upwind,
  MC and PPM, third to fifth for the WENO family; on the terrain grid it
  is 1e-2 (upwind) to 1e-4 (TENO6) at 64 cells.
- On the degree-1 grid the WENO weights come from physical densities
  (`IndicatorSpace::Auto`, section 7a of the extrusion study), so a uniform
  state gets nearly linear weights and the residual is the linear
  reconstruction's truncation error of `s det J` (TENO6 even 1e-14,
  not explained); the limiters (MC, PPM) read reference
  densities and see the det J jumps.
- Transport: the carrier is 3x better for upwind, 6x for TENO6 and PPM,
  25-35% better for MC and MP5, and 5-20% worse for WENO3/5/5-Z. TENO6 and
  PPM without the carrier treat the det J variation as structure (cutoff
  and extremum clipping); with it they are among the best rules (TENO6
  1.36e-3, PPM 1.09e-3, MP5 6.5e-4, the best).
- At CFL 0.4 MP5 and TENO6 with the carrier amplify round-off on exactly
  uniform data (MP5 blew up at N = 64, TENO6 drifted 2.5e-8): MP5 with
  `mp_alpha = 4` needs CFL <= 0.2 (its stability bound), and the anti-
  dissipative TENO6 seeds grow from 1e-16. At CFL 0.2 both are clean; the
  driver's default CFL is 0.2.

### 5.2 Atmosphere at rest over a mountain (`mountain`)

Compressible Euler in the collocated Lie-Poisson form of `column`
(section 2), on the terrain-following grid of [0, 20 km] x [0, 10 km]
(2N x N cells, periodic in x, walls at the ground and the lid) over a
mountain of 1 km. Isothermal and stable (constant Brunt-Vaisala
frequency) states, cells from the centre values (the value at the image
of the reference centre times the cell integral of 1) or from the de Rham
map; `|R| / |gravity term|` over the domain for the four transports of
the entropy density (none, mr, ratio, secant).

| state, cells | transport | 32 x 16 | 64 x 32 | 128 x 64 |
|---|---|---|---|---|
| isothermal, centre | every rule, every transport | 1e-15 to 5e-15 | 2e-15 to 7e-15 | 2e-15 to 6e-15 |
| isothermal, de Rham | none (WENO5) | 1.25e-2 | 2.98e-3 | 4.28e-4 |
| isothermal, de Rham | secant (WENO5) | 5.75e-5 | 7.00e-6 | 9.22e-7 |
| stable, centre | none (WENO5) | 1.04e-2 | 4.91e-3 | 2.40e-3 |
| stable, centre | ratio (WENO5) | 5.13e-3 | 2.46e-3 | 1.21e-3 |
| stable, centre | secant (every rule) | 2.5e-15 to 4.3e-15 | 2.4e-15 to 4.1e-15 | 3.6e-15 to 6.1e-15 |
| stable, de Rham | none / ratio (WENO5) | 9.3e-3 | 2.2e-3 | 3.2e-4 |
| stable, de Rham | secant (every rule) | 9e-14 to 2e-13 | 9e-15 to 2e-14 | 6e-15 to 1.3e-14 |

- The supplied secant face ratios balance the stable atmosphere over the
  mountain to round-off for every rule (centered, upwind, WENO5, WENO5-Z),
  with cells from centre values or the de Rham map, with or without the
  geometric carrier: both densities share each face's velocity
  conversion, so the face ratio is the same on mapped grids as on
  rectilinear ones. Without it the residual converges at first order
  from centre values (second to third from the de Rham map), and the
  centered ratio reference halves it for upwind-biased rules.
- The isothermal state is balanced by every transport from centre values
  (one density, uniform ratio); from the de Rham map it is not a discrete
  rest state (the same finding as in 1D, section 2: `dB_S` is not zero),
  and the secant only takes the residual from 1e-2 to 1e-5 to 1e-6
  (third order).
- The geometric carrier changes the residuals by at most 2% here: the
  balance comes from the face ratios, which are unit-free.

Recommendation: on mapped grids turn on the geometric carrier for every
density transported by a divergence-free (or nearly so) flux; it costs
nothing (a different table) and keeps uniform states for every rule. For
stratified rest states use the supplied secant ratio reference as in 1D;
it works unchanged on terrain-following grids. Supplied offset faces and
`FaceBound` with an offset reference need the carrier on mapped grids
(their face values are physical densities).

## 6. Exact Jacobians and one kernel pass (`run_jacobians.sh`, `results/jacobians/`)

With a reference the face value is `lam(w) . w + r_f` with `w` the
deviation, so the exact Jacobian in `alpha` is the derivative of the rule
at `w` (the forward-mode derivative of step 8 of the reconstruction plan);
the reference's part is constant (offset) or depends on the carrier only
(ratio reference with an unbounded mixing ratio). Limiters that read the
reference keep the Picard Jacobian. An offset reference on scalar n-forms
on pencils now runs in one pass of the kernel over `w`, which adds the
cached face values `r_f`; it agrees with the two-pass composition to
round-off (`tests/test_reference_jacobians.cpp`).

### 6.1 Cost of one pass (`cost`)

Seconds per apply of `i_V h` (the shallow water depth of section 1, 1D
400 cells and 2D 64^2, one rank): plain, the reference as two interior
products, and in one pass.

| rule | 1D two passes / plain | 1D one pass / plain | 2D two passes / plain | 2D one pass / plain |
|---|---|---|---|---|
| centered | 2.01 | 1.01 | 1.99 | 1.00 |
| upwind | 2.01 | 1.02 | 2.00 | 1.06 |
| WENO3 | 1.94 | 1.01 | 1.99 | 1.00 |
| WENO5 | 1.90 | 1.01 | 1.92 | 1.03 |
| WENO5-Z (eps 1e-40) | 1.76 | 1.02 | 1.77 | 1.04 |
| TENO6 | 1.71 | 1.00 | 1.70 | 1.02 |
| MC | 1.92 | 1.02 | 1.86 | 0.95 |
| MP5 | 1.91 | 1.01 | 2.00 | 1.11 |
| PPM | 1.82 | 1.07 | 1.77 | 1.01 |

The reference is free in one pass (the face values are computed once and
cached; the deviation is one vector update).

### 6.2 Newton and Picard with a reference (`implicit`)

Transport over the stored reference of section 3 (`alpha = alpha_ref +
delta p`, velocity `1 + 0.5 sin(2 pi x)`, 200 cells, T = 1) with the
implicit midpoint rule, each step solved to a relative residual of 1e-10
(at most 40 iterations) by defect correction with LU on the assembled
Jacobian; `p` smooth (`sin(6 pi x + 0.4)`) or a top hat (1 on [0.3, 0.5]).
Mean iterations per step (steps not converged), without / with the
reference (centered faces of order 4):

| rule | Jacobian | hat, delta 0.1, CFL 1 | CFL 4 | CFL 16 | smooth, delta 0.1, CFL 4 | CFL 16 |
|---|---|---|---|---|---|---|
| WENO5-JS eps 1e-6 | Picard | 6.4 / 5.8 | 15.6 (1) / 11.4 | 22.8 (2) / 16.4 (1) | 6.2 / 5.3 | 6.3 / 5.0 |
| | Newton | 2.8 / 2.7 | 5.0 / 4.1 | 8.0 / 7.2 | 2.8 / 2.7 | 3.3 / 3.2 |
| WENO5-Z eps 1e-6 | Picard | 5.7 / 5.1 | 16.8 (9) / 10.3 | 24.5 (6) / 18.5 (4) | 4.2 / 3.4 | 4.5 / 3.2 |
| | Newton | 2.6 / 2.4 | 5.3 / 4.2 | 7.7 / 6.8 | 2.5 / 2.3 | 2.5 / 2.6 |
| TENO6 smooth cutoff | Picard | 28.0 (159) / 27.3 (155) | 33.1 (57) / 31.4 (54) | 29.5 (13) / 32.1 (13) | 1 / 1 | 1 / 1 |
| | Newton | 7.3 (21) / 5.8 (11) | 24.2 (36) / 16.2 (15) | 26.7 (7) / 18.1 (4) | 1 / 1 | 1 / 1 |
| WENO5 (domain-mean eps) | Picard | 3.9 / 4.0 | 5.4 / 5.1 | 5.2 / 5.5 | 2.7 / 2.6 | 2.8 / 2.7 |

With delta 1e-3 every rule converges in at most 4.2 iterations on average
(Picard) and 3.2 (Newton), with and without the reference.

- The exact Jacobian with a reference converges like the one without:
  Newton takes 2.3 to 8 iterations where Picard takes 3.2 to 24.5 (and
  fails steps) for the smooth WENO rules, 1.2 to 3.2 times fewer, most at
  large CFL numbers on the top hat.
- The reference itself reduces the iterations: Picard by 10 to 39% (the
  weights act on the deviation, whose structure is the perturbation's, not
  the background's), Newton by up to 21% (one case 4% more); the TENO6
  cutoff fails fewer steps with it (Newton 15 instead of 36 at CFL 4).
- The domain-mean epsilon of the presets keeps Picard at 2 to 5.5
  iterations, fewer than Newton with a fixed epsilon at CFL 4 and above,
  as in section 8 of the extrusion study; with a reference too.
- The errors are those of the time step at these CFL numbers and the
  same with and without the reference to 1%.

Recommendation: keep the one-pass default; for implicit steps with a
reference use a differentiable rule and its exact Jacobian (or the
presets with Picard at large CFL numbers), as without a reference.

## 7. Limiters with a reference on block stencils (`run_block_limiters.sh`, `results/block-limiters/`)

`FaceBound::Positive` with an offset reference and the bounds of a ratio
reference now run in the block kernel (`Block`, `Directional`, `Sector`)
as they do on pencils (section 4): the block face value and its product
terms get the reference's constants (`r_f` and the difference of the
neighbours' face values for an offset reference; the face ratio times the
carrier's terms for a ratio reference). Driver modes `blocks-dry` and
`blocks-ratio`: 2D periodic unit square, transport by the velocity (1, 1)
for one period (exact solution: the initial state), SSP-RK3 at CFL 0.1
per axis. Specs ending in `/block`, `/directional`, `/sector` select the
stencil; the others are pencils.

**Bounded ratio** (`ratio-*`: carrier 1 on a smoothed square, 1e-8
outside; `sigma = sigma_ref + 0.5` on a strip, `sigma_ref = 1.5 + 0.5
sin(2 pi x) sin(2 pi y)`, bounds [1, 2.5]; options as in section 4.2).
Largest excursion of sigma outside the bounds and L1 error of sigma, N = 64:

| rule | mr | ref (excursion) | ref | ref-local | ref-relaxed | ref-global |
|---|---|---|---|---|---|---|
| WENO5, pencils | 2.85e-2 | 1.1 | 8.8e-2 | 3.36e-2 | 4.30e-2 | 4.60e-2 |
| WENO5, Block | 3.25e-2 | 15 | 2.3e-1 | 3.54e-2 | 7.89e-2 | 8.59e-2 |
| WENO5, Directional | 3.25e-2 | 14 | 2.2e-1 | 3.54e-2 | 7.76e-2 | 8.48e-2 |
| WENO5, Sector | 3.25e-2 | 14 | 2.2e-1 | 3.54e-2 | 7.74e-2 | 8.46e-2 |
| WENO5-Z eps 1e-40, pencils | 2.80e-2 | 0.064 | 3.12e-2 | 3.50e-2 | 2.90e-2 | 3.12e-2 |
| WENO5-Z eps 1e-40, Block | 3.70e-2 | 0.42 | 4.52e-2 | 3.70e-2 | 4.12e-2 | 4.55e-2 |
| MC, pencils | 3.74e-2 | 19 | 1.8e-1 | 3.66e-2 | 5.09e-2 | 5.88e-2 |
| Barth-Jespersen, Block | 4.43e-2 | 115 | 8.2e-1 | 3.78e-2 | 7.22e-2 | 8.03e-2 |

- Every bounded option keeps the ratio in its bounds (excursion 0) on every
  stencil, at 32 and 64 cells; the unbounded ratio reference leaves them by
  up to 115 (sigma of near-vacuum cells next to the carrier's edge).
- At CFL 0.2 per axis the relaxed and global bounds were left by 0.3 to 1.5
  on pencils and blocks alike: the condition of the ratio bounds,
  `(1 + c) kappa dt sum u+ |f| <= |c|` (`c = 1`, `kappa = 2`), allows 0.125
  per axis here. Local bounds held there by luck. The runs use 0.1.
- Local bounds give sigma errors close to those of the mixing ratio
  without a reference (3.5e-2 to 3.8e-2 on blocks against 3.3e-2 to
  4.4e-2); relaxed and global bounds keep
  the s error of the unbounded reference (WENO5 1.24e-2 against 1.44e-2 for
  mr) but double the sigma error on blocks, where the near-vacuum edge cells
  dominate it. On pencils WENO5-Z with a fixed epsilon is best with relaxed
  bounds (2.9e-2), as in 1D (section 4.2).
- Directional and Sector give the Block numbers to 1-4%: with the domain-mean
  epsilon of the WENO5 preset all three stay close to their linear weights.

**Dry island** (`dry-*`: depth `max(0, 1 - b) + 0.3` on a strip over the
island `b = 1.25 exp(-r^2 / 0.15^2)`, offset reference `-b`; variants
plain, +pos, +ref, +ref+pos). The reference is not an equilibrium of this
transport, so the case measures positivity and what the bound and the
reference cost. N = 64, smallest depth density over every stage and L1
error of h:

| rule | plain | +pos | +ref | +ref+pos |
|---|---|---|---|---|
| WENO5, pencils | -1.0e-2 / 1.020e-2 | 0 / 1.025e-2 | -2.0e-2 / 1.019e-2 | 0 / 1.020e-2 |
| WENO5, Block | -3.1e-2 / 9.63e-3 | 0 / 9.54e-3 | -3.2e-2 / 9.64e-3 | 0 / 9.46e-3 |
| WENO5, Directional | -3.1e-2 / 9.64e-3 | 0 / 9.55e-3 | -3.2e-2 / 9.64e-3 | 0 / 9.46e-3 |
| WENO5, Sector | -3.1e-2 / 9.64e-3 | 0 / 9.55e-3 | -3.2e-2 / 9.63e-3 | 0 / 9.46e-3 |
| WENO5-Z eps 1e-40, Block | -1e-5 / 1.37e-2 | 0 / 1.37e-2 | -3.0e-2 / 1.11e-2 | 0 / 1.12e-2 |
| Barth-Jespersen, Block | 0 / 1.84e-2 | 0 / 1.84e-2 | -5.6e-2 / 1.83e-2 | 0 / 1.80e-2 |
| upwind, Block | 0 / 8.56e-2 | 0 / 8.56e-2 | -7.7e-2 / 8.87e-2 | 0 / 8.88e-2 |

- With the bound the depth stays nonnegative (round-off, 1e-18) on every
  stencil, with and without the reference.
- With the reference and no bound every rule makes negative depths, the
  limited and upwind blocks too (which are positive without the reference):
  `r_f + w_u` is not bounded by the upwind cell, so the reference needs the
  bound on blocks as on pencils.
- The bound costs at most 1% of the L1 error; the blocks are 5-8% more
  accurate than pencils for the WENO5 preset; with WENO5-Z and a fixed
  epsilon the reference lowers the Block error by 19% (the deviation is
  smoother than the depth at the shore).

Recommendation: on block stencils use the reference limiters as on pencils
(`FaceBound::Positive` with an offset reference at a shore, bounded ratio
references with local bounds for near-vacuum carriers), at a time step
within the bounds' CFL condition, which counts every outflow face.

## 8. Conclusions

The recommendations by situation, with the numbers behind them, are in
the user guide (`docs/user-guide/products.rst`, "Choosing a reference").
In short:

- **Balance comes from the face values only where the rest state has two
  varying densities.** One-density rest states (lakes at rest in the
  velocity form, isothermal and isentropic columns, uniform ratios) are
  steady to round-off for every rule once the cells are a discrete
  equilibrium (centre values and the star from 0-forms); the de Rham map
  of a continuous rest state is not one, for any rule (sections 1, 2).
  That is GEMINA-DEC's lake a.
- **Stratified rest states need the supplied secant ratio**
  `-dB_h / dB_S`: round-off for every rule, resolution and stencil, from
  de Rham cells too except isothermal columns, and an 18 times smaller
  pulse error over thermal lake c (sections 2, 5.2). A centered ratio
  reference only moves the residual to the centered scheme's second order
  (lakes b and c of GEMINA-DEC: b exact, c second order).
- **A reference in motion needs centered faces of the rule's order**:
  face order 2 caps every rule at second order; 6 gives back the errors
  without a reference (section 3). The default stays 2, as decided for
  the plan (N.3).
- **Limiters must read the reference.** A reference without the bound is
  worse than no reference at a dry shore (WENO5 blows up; even upwind and
  limited blocks go negative); with `FaceBound::Positive` and bounded
  ratio references the depth and the ratio stay in bounds to round-off on
  pencils and blocks, at the bounds' CFL condition (sections 4, 7).
- **On mapped grids the geometric carrier** keeps uniform states for every
  rule and improves the low-order and TENO6 transport (section 5.1).
- **Cost and Jacobians are not an obstacle**: one kernel pass for offset
  references on scalar n-forms (1.00 to 1.11 times plain), 2.0 times for
  ratio references; Newton with the exact Jacobian converges as without a
  reference, and the reference makes Picard faster (section 6).

The runs predate the extrusion plan's new defaults (Z weights,
`EpsilonScale::Auto`): "WENO5" in these tables is Jiang–Shu with the
domain-mean epsilon, as the scripts' specs then meant. Rerunning a script
now runs the new preset under the same name.
