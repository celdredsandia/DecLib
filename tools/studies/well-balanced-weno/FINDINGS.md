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
