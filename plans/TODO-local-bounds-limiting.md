# Plan: local bounds-preserving limiting

This file is a plan, not documentation. It says which bounds the limiters
of DecLib++ keep today, what a local bound means for each kind of form,
what is missing, the design that adds it, how it is tested and documented,
the order of work, and the decisions (section N: Chris took every
suggested default on 2026-12-23). The matching items of
`TODO.md` are removed or narrowed as steps land; the file stays in `plans/`
as a record when the work is done.

Scope, as requested (Chris, 2026-12-23): add local bounds-preserving
limiting to the DecLib++ operators. His question on the way: are the
current limiters only positivity or global bounds? Section A answers it:
for a plain density yes, for a density carried by another (a mixing
ratio) a local bound exists already, in a restricted form.

**Status: finished. Steps 1 (pull request #219), 2 (pull request #220), 3
(pull request #221), 4 (pull requests #227, #228 and #229), 5 (pull request
#235), 6 (pull request #238), 7 (pull request #247) and 8 (pull request #248) are done.** Chris answered the 16 questions
of section N on 2026-12-23, all as suggested, and gave the go for step 1
the same day. Steps run one at a time on Chris's go.

**Requirement for every step** (Chris, 2026-12-23): every new operator
and option uses the stencil language (written as statements, or lowered
to it) and is fully differentiable in all its inputs. A step that cannot
meet this for some case says which one and why, and adds it to `TODO.md`.

**What landed on `main` since the plan was written.** Pull request #214
added `FluxLimiter` (Zalesak's factors for given face fluxes and given
bounds), `FaceValue` and `NeighbourExtremum`, stencil operators on both
mappings with walls. Sections A to L were written before it; section M,
step 4, says what is left of that step.

The statements marked "measured" come from a small offline study written
for this plan (NumPy, not library code). Its scripts and output are in the
project files folder, `local-bounds-study/` (not in the repository):

- `lbp2d.py`: flux-form transport of a density on a periodic unit square,
  WENO5-Z pencil face values with the fixed tiny epsilon (the library's
  default family), velocity order 2, SSPRK3, LeVeque's slotted cylinder,
  cone and hump at 100 x 100 cells, one solid-body revolution and the
  time-reversing deformation; every limiter blends the face value toward
  the upwind cell, as the library's do;
- `lbp1d.py`: the orders of the same limiters on smooth data, a
  compressive 1D flow, and the advective form of 0-forms.

The numbers are those of the study's scheme, not of the library; step 2
repeats them with the library's study driver.

Contents

- A. What exists now
- B. What a local bound is, form by form
- C. The limiter the library has, analysed
- D. What is missing
- E. Design: one interval limiter, three carriers
- F. Design: neighbourhoods and smooth extrema
- G. Design: a flux-sum limiter that takes the time step
- H. Walls, cut cells, block stencils, mapped grids
- I. TRiSK operators
- J. Linearization, derivatives, adjoints and the stencil language
- K. Interface
- L. Tests, study and documentation
- M. Order of work
- N. Decisions
- O. Not in this plan
- P. References

---

## A. What exists now

Every limiter of the extrusion blends a face value toward the upwind
cell, `a_f <- a_u + theta_f (a_f - a_u)`, with the largest `theta_f` in
`[0, 1]` that puts the face value in a closed-form interval
(`clip_theta()` in `src/stag/interior.cpp`). `theta_f` is frozen with the
reconstruction weights, so every linearization stays linear with an exact
matrix-free adjoint, and no limiter reads a time step.

| Limiter | What it bounds | Kind of bound | Where |
|---|---|---|---|
| `FaceBound::Positive` | Face values in `[0, kappa a_u]`; a forward Euler step keeps `alpha >= 0` when `kappa C <= 1` (`C` the upwind Courant number of the cell, `dt sum_out u_f |f| / |c|`) | One-sided, global | Every degree; with reference states on `n`-forms; pencils and blocks |
| `MixingRatio` with `RatioBounds::Local` (the default) | The ratio `sigma = alpha / rho` of two densities: after a forward Euler step `sigma_i` lies in the range of the cell and its two neighbours along each reconstruction axis, when `(1 + c) kappa C <= 1` (a quarter of the upwind CFL number with the defaults `c = 1`, `kappa = 2`) | **Local** | Twisted scalar `n`-forms with a carrier, pencils and blocks, no cut cells |
| `RatioBounds::Global` | `MixingRatio::lower <= sigma <= upper` | Global | Same |
| `RatioBounds::Relaxed` | The local bounds widened by `ratio_relaxation` (0.5) times the largest second difference nearby | Local up to `O(h^2)` on smooth data; only the global bounds at a discontinuity (C.5) | Same |
| `Reconstruction::Limited` (MC, Koren, superbee), `MP5`, `PPM`, the MP clip | Each pencil's face value against that pencil's cells | 1D monotonicity of the face value; no bound of the update in 2D or 3D (measured in the reconstruction study: MP5 and PPM undershoot by up to 1%) | Pencils |
| `BlockLimiter::BarthJespersen` | Face values in the range of the `3^n` block | Local bound of the face value, no proof for the update; second order | `Block` stencil |
| `TriskQ`, `MassFluxRatio` | Nothing: their own upwind and Jiang-Shu WENO edge values | None | 2D TRiSK |
| `LieDerivative` of 0-forms (`L_X f = i_X df`) | Nothing: the limiters act on `df` and do not bound `f` | None | |

So "positivity or global bounds only" is right for a plain density and
for everything else except a mixing ratio. A mixing ratio has a local
minimum and maximum principle already; what it lacks is listed in
section D.

Other facts the design leans on:

- A limited face value is a set of weights `lam` over the cells the
  reconstruction reads (plus a constant with a reference state);
  everything downstream sees only `lam`.
- The limiter helpers are templated on the number type (`Num`): one
  definition gives the values, the dual-number derivative of the active
  branch, and the statements of the stencil representation
  (`lowering_v<Num>`, with `ad::select`, `ad::min`, `ad::max`).
- `ExtrusionOptions::geometric_carrier` reconstructs the physical density
  `alpha_c / |c|` of an `n`-form on a mapped geometry and moves it with
  the physical flux; limiters and bounds then act on the physical
  density.
- Time stepping lives in user libraries. The user guide says that flux
  corrected transport and MOOD belong in the user's stepper
  (`products.rst`, "Combining with a posteriori limiting").
- The stencil plan (`plans/TODO-stencil-dsl.md`) ends with every operator
  written as statements, compiled, with derivatives from the statements.
  New operators of this plan are written that way from the start
  (section J).

## B. What a local bound is, form by form

A local bound is the discrete form of a maximum principle of the
continuous transport, so it exists only where the continuous one does.

1. **A ratio of two densities.** If `alpha` and `rho` are twisted
   `n`-forms moved by the same flux, `sigma = alpha / rho` is advected:
   `D sigma / Dt = 0` for every velocity, divergent or not. The discrete
   target: after a forward Euler step,
   `min_{N(i)} sigma^n <= sigma_i' <= max_{N(i)} sigma^n` for a
   neighbourhood `N(i)` of cell `i` that holds the cells it imports from.
   Strong-stability-preserving Runge-Kutta methods inherit it. This is the
   case the library covers (`MixingRatio`).
2. **A plain density.** A density obeys a maximum principle only when the
   flow is divergence free. In general the bounded quantity is its ratio
   to the transported volume: with `mu_i' = |c_i| - dt (dF)_i`,
   `alpha_i' / mu_i'` stays in the local range of `alpha / |c|`. It is
   case 1 with the volume form as the carrier, and it is what Zalesak's
   bounds from the low-order update mean. Not covered today.
3. **A 0-form.** `L_X f = i_X df` is the advective form:
   `D f / Dt = 0` for every `X`, so `f` obeys a maximum principle without
   any carrier. Not covered today.
4. **Potential vorticity in TRiSK.** `q = eta / (R h)` is a ratio whose
   carrier is the dual-cell mass `R h` with the flux `W F`. A local
   bound exists for the form `Q = q_e W` (`QScheme::Accurate`); the
   energy-conserving `Q` averages `q_e` over pairs of edges, which is not
   a face value times a flux (section I).
5. **Forms of degree `1 <= k < n` and bundle-valued forms.** Velocities,
   circulations, vector-valued densities: no maximum principle, so no
   local bound. Not covered (section O).
6. **Systems.** The invariant domains of the models built on the library
   are linear in its variables: for compressible Euler in
   `(rho, m, s)`, `rho > 0` and the local minimum principle of the
   specific entropy are cases 2 and 1. Nonlinear constraints (positive
   internal energy in conserved variables) are not covered (section O).

## C. The limiter the library has, analysed

### C.1 The lemma, with a neighbourhood and a band per cell

Write `Phi_f >= 0` for `dt` times the carrier's mass flux through face
`f`, `m_i = rho_i |c_i|` for the carrier's mass, and give each cell an
interval `[lo_i, hi_i]` that contains `sigma_i`. If every face `f` with
upwind cell `i` and downwind cell `j` has

```
lo_j <= sigma_f <= hi_j                                           (import)
sigma_i - c_i (hi_i - sigma_i) <= sigma_f <= sigma_i + c_i (sigma_i - lo_i)   (export)
```

then `lo_i <= sigma_i' <= hi_i` whenever
`(1 + c_i) sum_out Phi_f <= m_i`. Proof: the new mass of `alpha` is
`sigma_i (m_i - sum_out Phi) - sum_out Phi (sigma_f - sigma_i) + sum_in Phi sigma_f`;
the export bound gives
`>= lo_i (m_i - sum_out Phi + sum_in Phi) + (sigma_i - lo_i)(m_i - (1 + c_i) sum_out Phi)`,
and the first bracket is the new carrier mass. With the carrier's own
face bound `rho_f <= kappa rho_i` the condition is
`(1 + c_i) kappa C_i <= 1`.

Nothing in the proof depends on which cells `[lo_i, hi_i]` comes from, on
whether it is widened, or on whether `c_i` varies from cell to cell.
The library uses one interval per axis (the cell and its two neighbours
along the reconstruction axis); the result is then the range of the
`2n + 1` cells of the star. Measured: with the per-axis intervals the 2D
update stays in the star range to round-off (`1e-16`).

### C.2 It is monolithic convex limiting with the upwind flux

Kuzmin's monolithic convex limiting (MCL, 2020) writes the low-order
scheme as `m_i du_i/dt = sum_j 2 d_ij (ubar_ij - u_i)` and limits the
antidiffusive flux so that `ubar_ij + f_ij / (2 d_ij)` stays in
`[u_i^min, u_i^max]`. With the upwind flux as the low-order flux,
`2 d_ij = |F_ij|` and the bar state is the upwind value. On an outflow
face the constraint becomes `2 a_i - a_f` in `[lo_i, hi_i]`, the export
bound with `c = 1`; on an inflow face it becomes `a_f` in
`[lo_j, hi_j]`, the import bound. Its time step condition
`dt sum_j 2 d_ij <= m_i` is `(1 + c) C <= 1` for a divergence-free flow.

So `RatioBounds::Local` with `ratio_band = 1` is MCL for the upwind flux,
with the carrier handled by sequential limiting, and the expectation
`TODO.md` held until this plan (that a bar-state version would allow
"the full upwind CFL number") was not right: the factor `1 + c` is the
price of limiting each face without knowing the time step, not of the
formulation. `TODO.md` no longer says so; its entry for this plan is under
"5. Transport", Now.

### C.3 A band from the Courant number does not reach the full CFL number

The lemma holds with `c_i = 1 / C_i - 1`, the outflow bound of Thuburn's
(1996) multidimensional limiter with the worst-case inflow. It keeps the
local range up to `C = 1`. Measured: it helps at small Courant numbers
and falls toward upwind near 1, because a per-face bound must assume the
worst for every other face (a linear profile is clipped above
`C = 2/3`).

### C.4 Summing the fluxes does

Zalesak's limiter compares the sum of the antidiffusive fluxes into a
cell with the room the low-order update leaves, so it limits only what
the cell's budget requires. It needs the time step and two passes (cell
sums, then faces).

Measured (L1 error relative to the L1 norm of the data; one revolution
and one deformation period; CFL is the upwind Courant number):

| Limiter | CFL | Rotation L1 | Deformation L1 | Local range kept |
|---|---|---|---|---|
| Upwind | 0.45 | 1.116 | 0.919 | yes |
| WENO5-Z, no limiter | 0.45 | 0.190 | 0.232 | no (min -0.019 in the rotation, max 1.059 in the deformation) |
| `Positive`, `kappa = 2` | 0.45 | 0.194 | 0.234 | no (positive) |
| Interval, per-axis cells, `c = 1` (today's `Local`) | 0.45 | 0.260 | 0.308 | round-off |
| Interval, star, `c = 1` | 0.45 | 0.229 | 0.280 | round-off |
| Interval, `3^n` block, `c = 1` | 0.45 | 0.218 | 0.269 | the block's range |
| Courant band, star | 0.45 | 0.209 | 0.254 | round-off |
| Courant band, star | 0.9 | 0.403 | 0.433 | round-off |
| Zalesak, star | 0.45 | 0.206 | 0.248 | its own bounds |
| Zalesak, star | 0.9 | 0.212 | 0.258 | its own bounds |
| Interval, star, relaxed 0.5, global `[0, 1]` | 0.45 | 0.195 | 0.236 | global only at jumps |
| Zalesak, star, relaxed 0.5, global `[0, 1]` | 0.9 | 0.195 | 0.233 | global only at jumps |

The interval limiters at CFL 0.9, beyond their bound of 0.5, leave the
local range (by 0.02 in the rotation, 0.17 in the deformation). The
Zalesak rows use his classical bounds (the cell, its neighbours and their
low-order updates), which reach one cell further than the star.

What the table says: a strict local bound costs 37% in L1 today; a wider
neighbourhood recovers half of that at no other cost; a flux-sum limiter
recovers a little more and is the only one that works up to the full
upwind CFL number; and most of the remaining loss is the clipping of the
cone's and the hump's smooth extrema, which relaxed bounds remove.

### C.5 Smooth extrema

Measured in 1D on `1 + sin(2 pi x) / 2` (40 to 320 cells): every strict
local bound (interval, Courant band, Zalesak) converges at 2.3 in L1 and
1.5 in the max norm; every one of them with the relaxation of
`RatioBounds::Relaxed` converges at 5.0 with the errors of the unlimited
scheme.

`Relaxed` widens the bounds by half the largest second difference among
the cell and its neighbours. At a discontinuity that second difference is
the jump, so the bounds widen by half the jump: the local bound is gone
exactly where it matters, and only the global bounds hold there. The
measured local excursions of the relaxed limiters on the 2D shapes are
0.02 to 0.04, against 0.03 to 0.07 for the unlimited scheme.

### C.6 A compressive flow

Measured in 1D with `u = 1 + 0.6 sin(2 pi x)` and a jump from 1 to
`1e-10`: the interval limiter applied to the plain density with the
volume as the carrier keeps `alpha' |c| / mu'` in the local range to
round-off at CFL 0.45, and the density positive; at 0.9 it fails, as the
lemma says, and the Courant band keeps both.

### C.7 0-forms

In the advective form, `f_v' = f_v - dt sum_b u^b g_b` with `g_b` the
reconstruction at the vertex of the densities `df / |e|` of the edges
along `b`. If each `g_b` lies between 0 and `kappa` times the upwind
edge's density (in its sign), then
`f_v' = f_v - dt sum_b |u^b| r_b (f_v - f_{w_b}) / h_b` with `r_b` in
`[0, kappa]` and `w_b` the upwind neighbour along `b`: a convex
combination of `f_v` and its upwind neighbours when
`kappa dt sum_b |u^b| / h_b <= 1`. This is `FaceBound::Positive` without
the assumption that the density is positive.

Measured (WENO5-Z of the edge densities, the 2D shapes as vertex values,
one revolution at 100 x 100): the signed bound with `kappa = 2` keeps
every forward Euler stage inside the range of the vertex and its
neighbours exactly (the unlimited scheme leaves it by 0.026) at an L1
error of 0.0320 against 0.0224 unlimited; on smooth 1D data it converges
at 2.3 (L1) and 1.5 (max), like the cell bounds. Widening by second
differences of the edge densities does not restore the order (2.4 and
1.6): the interval's width at an extremum of `f` is a first difference of
the edge densities. Widening by those restores fifth order but removes
nearly all of the limiter in 2D (excursions of 0.026 again). A relaxation
for 0-forms that does both was open here; step 3 found one (F.2).

## D. What is missing

1. **Plain densities** have positivity only (B.2).
2. **0-forms** have nothing (B.3).
3. **The neighbourhood** of a local bound is the reconstruction axis
   only, which clips more than a local bound needs to (C.4).
4. **Smooth extrema**: `Local` clips them to first order and `Relaxed`
   gives up the local bound at discontinuities (C.5). Nothing in between.
5. **The time step restriction and the worst-case clipping** of a
   limiter that does not know the time step (C.2 to C.4). The user guide
   leaves flux-corrected transport to the user's stepper, where it has no
   derivatives, no compiled kernel and no tests.
6. **Cut cells**: a mixing ratio of forms hosted on the dual complex of a
   grid with a non-periodic axis throws `TypeError`, so with
   `straight_on_primal` a bounded grid has no bounded tracer at all.
7. **TRiSK**: the depth of `MassFluxRatio` and the potential vorticity of
   `TriskQ` are not limited (`TODO.md` lists both).
8. **The sixth-order product** of velocity order 6 is off with a face
   bound, because clipping terms that reach two cells away broke the
   cell bounds (`TODO.md`). A flux-sum limiter does not care what the
   high-order flux is made of.
9. **Documentation**: the user guide does not say in one place which
   bound each limiter proves, for which time step, and which it only
   shows in benchmarks. The sections "Bound-preserving limiters" and
   "Exact Jacobians" of `products.rst` and the header also describe the
   limiters' derivatives differently (left out of the Jacobians in one,
   the active branch in the others); step 1 reconciles them with the
   code.

## E. Design: one interval limiter, three carriers

The lemma of C.1 covers every bound the library needs if the carrier is
allowed to be one of three things.

### E.1 A transported density (exists)

`MixingRatio{carrier, lower, upper}`. Unchanged, except for the options
of section F.

### E.2 The volume form (new): local bounds of a plain density

`MixingRatio::volume(lower, upper)` makes the volume form the carrier:
the ratio is the physical density `sigma_c = alpha_c / |c|`, the
carrier's face value is 1 (the `det J` of the flux conversion on a mapped
geometry, as with the geometric carrier), and the carrier needs no
storage, no reconstruction and no face bound. Every `RatioBounds`, the
band, and the options of section F apply as they do with a stored
carrier. What is proved is B.2: `alpha' / mu'` in the local range under
`(1 + c) C <= 1`, hence a local minimum and maximum principle for
discretely divergence-free fluxes and the compression-aware bound
otherwise. A uniform density under a divergence-free flux is steady for
every rule, as with the geometric carrier.

`FaceBound::Positive` is the special case `lower = 0`, `upper` infinite,
`RatioBounds::Global`, `kappa = 1 + c`. It stays as it is (it also serves
as the carrier's own bound and works on every degree); the docs say how
the two relate.

On a mapped geometry the volume carrier is the geometric carrier's path
with ratio bounds, so it takes that path's restrictions with it until
step 5.

### E.3 None (new): the signed bound for 0-forms

`FaceBound::Monotone`: the face value lies between 0 and
`kappa a_u`, in the sign of `a_u` (C.7). On a positive density it is
`Positive`. On the 1-form `df` inside `L_X f = i_X df` it makes `f` local
extremum diminishing under `kappa dt sum_b |u^b| / h_b <= 1`, on either
complex, for a vector or a flux velocity, on rectilinear and mapped
geometries (the proof is in index space). `d L_X f = L_X df` is kept: both
sides use the same interior product of `df`.

It is accepted on every degree, like `Positive`; the docs state the
guarantee only for 0-forms and for densities.

## F. Design: neighbourhoods and smooth extrema

### F.1 Neighbourhoods

`ExtrusionOptions::ratio_neighbourhood`:

- `Axis` (today): the cell and its two neighbours along the
  reconstruction axis; the update stays in the star's range.
- `Star`: the `2n + 1` cells sharing a face; the same guarantee with less
  clipping (measured: L1 0.229 against 0.260).
- `Block`: the `3^n` cells sharing a vertex; the guarantee is the block's
  range (0.218). It is the natural choice on the block stencils.

Cells with no positive carrier, and cells beyond an outflow boundary, are
left out as today; exterior values on the inflow side count as
neighbours, so inflow data enter the bounds.

The default stays `Axis` until the conclusions (step 7), then becomes the
one the library's study measures best, as the reconstruction plan did
with its defaults.

### F.2 Smooth extrema

Three candidates between `Local` and `Relaxed`, to be measured in step 2
with the library and the mixing diagnostics of Lauritzen and Thuburn
(real mixing, unmixing, overshoot), which the 2D shapes test cannot tell
apart:

1. **Curvature test** (the measure of Suresh and Huynh's MP5 interval):
   widen by the smallest of the neighbouring second differences if they
   share a sign, by nothing otherwise. Zero at a jump, the full widening
   at a smooth extremum. Measured: fifth order on the smooth 1D data. It
   still widens at the foot of a smeared front, where the profile is
   convex.
2. **Capped relaxation** (Guermond, Nazarov, Popov and Tomas, 2018):
   the second-difference widening capped by a fraction of the local range
   that shrinks with `h` (their `r_h` is `h^{3/2}` scaled).
3. **Extremum switch**: relax only in cells that are a local extremum of
   their neighbourhood, by the curvature measure.

The outcome is one new `RatioBounds` value (or a change of what `Relaxed`
means, question N.7), with the measured trade recorded.

**Outcome (step 2): `RatioBounds::SmoothExtrema`**, candidates 1 and 3
together, with a stricter curvature test: zero on monotone data (the smaller
of the largest rise and the largest fall among five cells caps the widening)
and zero where one second difference is twice another. Asking only that the
second differences share a sign overshoots in 2D, because features two or
three cells wide have a curvature of one sign too. Candidate 2 as written
above cannot work: the local range is `O(h^2)` at an extremum, so a fraction
of it clips the extremum. With Guermond's cap, relative to the size of the
data, it reached full order only on fine grids. The numbers are in
`tools/studies/local-bounds/FINDINGS.md`, section 2.

For the signed bound of 0-forms the analogous relaxation was open (C.7).
**Outcome of step 3**: it exists. The second differences that matter are
those of `f`, the first differences of the edge densities, and the test for a
steady curvature is what keeps the limiter in 2D (the trials of C.7 widened
without it). `FaceBound::SmoothExtrema` has the errors of the unlimited
scheme on smooth data and leaves `[0, 1]` in no run of the study
(`FINDINGS.md`, section 3).

### F.3 The Courant band

Not planned (question N.6): where it helps (small Courant numbers) the
neighbourhood and the flux-sum limiter help more, and near the full CFL
number it falls to upwind.

## G. Design: a flux-sum limiter that takes the time step

A new operator, `FluxLimiter`, separate from the extrusion. (An operator
of this name is on `main` since pull request #214. It computes the
factors `theta` below from a state, bounds and fluxes that the caller
supplies; the rest of this section is the part still to build on it.)

**What it computes.** Given a density `alpha`, a low-order flux `F_L` and
a high-order flux `F_H` (twisted `(n-1)`-forms), the time step and
bounds, Zalesak's blend factors `theta_f` in `[0, 1]` and the limited
flux `F_L + theta (F_H - F_L)`:

```
alpha_L = alpha - dt d F_L                              the low-order update
A_f     = dt (F_H - F_L)_f                              antidiffusive flux
P_i^+-  = sums of A into / out of cell i
Q_i^+-  = room between alpha_L,i and the bounds of cell i
R_i^+-  = min(1, Q_i^+- / P_i^+-)
theta_f = min(R^+ of the receiving cell, R^- of the giving cell)
```

With a carrier (a stored density with its own limited flux, or the
volume) the bounds are bounds of the ratio and `Q` uses the carrier's new
mass, so a tracer is limited consistently with the mass flux and a
uniform ratio is kept.

**Why a separate operator.**

- It needs the time step, which no other operator of the library has.
- It is two passes with cell fields in between, not a per-face rule.
- It takes any pair of fluxes: block stencils, the sixth-order product of
  velocity order 6 (D.8), a centered high-order flux, the TRiSK mass
  flux. The low-order flux must be bound preserving (upwind).
- The extrusion's limiters stay what they are: free of the time step,
  usable in an implicit solve, the right default.

**Structure it keeps.** The limited flux is a blend of two fluxes with
frozen `theta`, so it is conservative, linear in the two fluxes with
`theta` frozen, and when both are extrusions it is again a face value
times a velocity: `a_f = (1 - theta_f) a_f^L + theta_f a_f^H`.
`FluxLimiter::blend()` returns `theta` as a form (one number per face),
so a model can use the same face values in its momentum equation, the
way `MassFluxRatio::ratio()` is used: the pairing adjoint of the frozen
transport is the blend of the two adjoints, and a Lie-Poisson bracket
built with it stays antisymmetric.

**Bounds.** The same choices as the interval limiter: neighbourhood
(F.1), strict or relaxed (F.2), global bounds. By default the bounds
come from the values before the step, over the neighbourhood, so the
guarantee is the same local range the interval limiter gives. Zalesak's
classical bounds (which add the low-order update) are an option.

**Time step.** A scalar in a `GlobalSpace`, held by reference like a
carrier, so that a stepper changes it without rebuilding anything and a
graph can differentiate through it (question N.3). The guarantee is for
forward Euler steps of that size and their convex combinations: an SSP
Runge-Kutta stage calls the operator with the stage's step. Outside that
(a non-SSP stepper, an implicit stage) the operator still returns a
conservative blend, without a guarantee; the docs say so.

**Convenience.** `LieOptions::flux_limiter` for `n`-forms builds
`d FluxLimiter(alpha, i_X^{upwind} alpha, i_X^{scheme} alpha)` as one
composed operator (step 4, last part).

**Options to measure in step 4, off by default:** Zalesak's prelimiting
(drop antidiffusive fluxes that point down the gradient of the low-order
update), and a second pass over what the first rejected (Schär and
Smolarkiewicz, 1996).

## H. Walls, cut cells, block stencils, mapped grids

- **Walls with `twisted_on_primal`** (densities on whole primal cells):
  as today. Exterior values on the inflow side are low-order data and
  enter the bounds; an outflow face has no downwind cell, so it has no
  import bound. For `FluxLimiter` the antidiffusive flux of a boundary
  face is limited against the one cell it has.
- **Cut cells** (`straight_on_primal` on a bounded grid: densities on
  dual cells cut by the walls). The extrusion handles their boundary
  fluxes in a closure node; mixing ratios and the geometric carrier
  refuse them. Step 5 extends the ratio machinery to them: the ratio of a
  cut cell is its content over its cut volume, the closure's boundary
  flux is a face value times a flux like any other, and the lemma does
  not care about the cell's shape. The step starts by reading the closure
  and may split; it is planned, not yet designed in detail.
- **Block stencils** (`Block`, `Directional`, `Sector`): the interval
  limiter acts on the block's face value and upwind cell as today; the
  volume carrier, the neighbourhoods (default `Block` there) and
  `Monotone` come with it. `FluxLimiter` does not see the stencil at all.
- **Mapped grids**: the volume carrier bounds the physical density
  (E.2); `Monotone` is index-space algebra; `FluxLimiter` reads cell
  volumes (`|c|` physical), nothing else of the geometry.
- **Reference states** (well-balanced reconstruction): bounds of a ratio
  reference work as today with the new neighbourhoods. The volume carrier
  with an offset reference (a lake at rest with a locally bounded depth)
  is the clip of F.1 started from the balanced value, as
  `bound_positive_ref()` does for positivity: part of step 1 if it falls
  out of the existing code, otherwise an item of `TODO.md`.

## I. TRiSK operators

- **Depth in `MassFluxRatio`.** The mass flux with the ratio is
  `hhat_e (star u)_e`: a face value times a velocity, so the lemma
  applies. `MassFluxRatioOptions::bound` (`None`, `Positive`, and the
  local bounds of the volume carrier) limits `hhat_e` with the same
  helpers. Energy conservation is untouched (the same `r` multiplies both
  terms for any `r`); potential vorticity compatibility is already lost
  where `r != 1`. This gives a positive, energy-conserving layer
  thickness under `kappa C <= 1`.
- **Potential vorticity in `TriskQ`.** With `QScheme::Accurate` the PV
  flux is `q_e (W F)_e` and the dual mass obeys
  `d (R h)/dt = -d (W F)`, so a bound on `q_e` against the two dual cells
  across the edge gives `q` a local bound. `TriskQOptions::bound` adds it
  for the WENO edge values. With `QScheme::EnergyConserving` the same
  option limits `q_e`, the docs say that no bound of `q` follows, and the
  step measures what it does in the shallow water example.
- Both keep their own reconstructions for now; moving them onto the
  extrusion's families is the existing item of `TODO.md`.

## J. Linearization, derivatives, adjoints and the stencil language

- **Frozen linearization.** Every new rule produces `theta` (or the
  weights `lam`) from the data and freezes it: the linearizations stay
  linear with exact matrix-free adjoints, `linearization(alpha)` applied
  to `alpha` gives the operator, and the transports stay usable in
  Lie-Poisson brackets.
- **Derivatives.** Every new rule is built from `min`, `max`, `select`
  and divisions: piecewise smooth. The operators declare
  `DerivativeQuality::Piecewise` and give the derivative of the active
  branch, as the face bound does now (and the mixing ratio through the
  frozen extrusion node). `FluxLimiter` is piecewise in all its inputs,
  the time step included.
- **One definition.** The interval rules (volume carrier,
  neighbourhoods, relaxations, `Monotone`) are written once in the
  `Num`-templated helpers next to `ratio_bounds()` and `clip_theta()`,
  which serve the value kernels, the dual-number derivative and the
  lowering alike. `FluxLimiter` is written directly as statements (the
  antidiffusive flux, the cell sums, the factors), with the plumbing step
  7a of the stencil plan built for `StencilOperator`: its action, its
  derivatives and its assembly run its own lowered statements, compiled,
  with the host evaluator as the fallback. No hand-written kernel is
  added for it.
- **Order with the stencil plan.** Step 8 of that plan moves the existing
  operators onto their lowered statements and deletes their kernels. The
  two plans touch `src/stag/interior.cpp` and merge like any two
  branches; if step 8 reaches the extrusion first, the rules of this plan
  are written in the lowering only.
- **Halo.** `Star` and `Block` read the neighbours of the upwind and the
  downwind cell off the pencil, inside the box of ghost cells the `Axis`
  bounds already reach along the axis (two cells from the face).
  `FluxLimiter` reads its flux inputs two faces away; the halo analysis
  of the stencil representation sizes that.

## K. Interface

C++ (names are proposals):

```cpp
// E.2: local bounds of a plain density (the volume form as the carrier).
ExtrusionOptions o;
o.reconstruction      = Reconstruction::WENO;
o.ratio_bounds        = RatioBounds::Local;              // or the relaxed choice of step 2
o.ratio_neighbourhood = RatioNeighbourhood::Star;        // F.1; Axis by default
auto s = ExtrusionScheme::create(o);
auto ix = InteriorProduct::create(V, Tn, s, MixingRatio::volume(0.0, 1.0));
LieOptions lo;
lo.mixing_ratio = MixingRatio::volume();                 // no global bounds
auto L = LieDerivative::create(u, Tn, s, lo);

// E.3: a locally bounded 0-form.
o.bound = FaceBound::Monotone;                           // or SmoothExtrema (step 3)
auto Lf = LieDerivative::create(u, S0, ExtrusionScheme::create(o));

// G: the flux-sum limiter; dt lives in a GlobalSpace and is held by reference.
FluxLimiterOptions fo;
fo.neighbourhood = RatioNeighbourhood::Star;
fo.bounds        = RatioBounds::Local;
auto lim  = FluxLimiter::create(Tn, MixingRatio::volume(0.0, 1.0), &dt, fo);
Form flux = (*lim)(alpha, low_flux, high_flux);          // twisted (n-1)-form
Form th   = lim->blend(alpha, low_flux, high_flux);      // theta, one number per face
```

Python mirrors it: `dl.MixingRatio.volume(lower, upper)` (and
`volume=True` next to `carrier=` on `dl.LieDerivative`),
`ratio_neighbourhood=dl.RatioNeighbourhood.STAR`,
`dl.FaceBound.MONOTONE`, `dl.FluxLimiter(space, carrier, time_step, ...)`
with `blend()`.

Scheme names gain `-volume`, `-star` or `-block`, `-monotone` and the
name of the relaxation. Errors (`TypeError`, at construction): the volume
carrier on forms that are not twisted scalar `n`-forms; any ratio bound
with the centered reconstruction; `FluxLimiter` on spaces other than
twisted scalar `n`-forms and their fluxes; what step 5 has not lifted
yet.

## L. Tests, study and documentation

**Tests**, looped over dimensions 1 to 3, both mappings, periodic and
bounded grids with inflow data, 1, 2 and 4 ranks, pencil and block
stencils where the feature exists:

- the bound itself: every forward Euler stage of SSPRK3 at the stated
  time step keeps the stated range to round-off (the local range of the
  chosen neighbourhood; `alpha' |c| / mu'` in a compressive flow; the
  vertex neighbourhood for 0-forms), and a run just beyond the stated
  time step is allowed to fail;
- conservation to round-off, and a uniform ratio (a uniform density
  under a discretely divergence-free flux) kept exactly;
- unclipped, the face value is the reconstruction's own (the limiter
  changes nothing where the data sit inside their bounds);
- orders on smooth data: the strict bounds at their measured rates, the
  relaxed choice at the scheme's order;
- affine covariance: the limiter commutes with
  `sigma -> a sigma + b`;
- frozen linearization consistency, `check_adjoint`, Taylor tests of the
  piecewise derivative away from kinks, and the entries of
  `tests/test_contract.cpp` for every new operator and option;
- `FluxLimiter`: `theta = 1` where the high-order update is inside the
  bounds, `theta = 0` reproduces the low-order update, the guarantee up
  to the full upwind CFL number, the blend's pairing adjoint, and the
  same numbers compiled and through the host evaluator;
- Python tests of the same on 1 and 4 ranks.

**Study** (`tools/studies/local-bounds/`, `FINDINGS.md`): the modes of
`tests/extrusion_study.cpp` (the 1D Jiang-Shu combination, the 2D
rotation and deformation with the Lauritzen-Thuburn mixing diagnostics,
the 3D swirl, the curvilinear cases) with the new limiters as spec
tokens; cost per application; the tables of section C repeated with the
library.

**Documentation**, per `AGENTS.md`, in the pull request of each step:

- `products.rst`, "Bound-preserving limiters", rewritten around the lemma
  and the three carriers, with a table of what each limiter proves, under
  which time step, and what it only shows in benchmarks; the statements
  about the limiters' derivatives reconciled; a section for `FluxLimiter` in
  place of "Combining with a posteriori limiting"; "Choosing a limiter"
  in the conclusions;
- a theory page `docs/theory/bound-preserving-limiting.md` with the
  proofs (the lemma, the equivalence with MCL, the 0-form case, Zalesak
  with a carrier) and the measured tables;
- Doxygen and NumPy docstrings for every new name, the test files in
  `docs/developer/testing.rst`, `README.md` status and `TODO.md`;
- an example (a tracer and a density in a deformational flow with every
  bound checked), run as a test.

## M. Order of work

One pull request per step, each on its own new branch from `main`, on
Chris's go. Steps 3, 4, 5 and 6 are independent once step 1 is in.

1. **The volume carrier and the neighbourhoods.**
   `MixingRatio::volume()`, `RatioNeighbourhood` (`Axis`, `Star`,
   `Block`) for stored and volume carriers, on pencils and blocks,
   rectilinear and mapped (through the geometric carrier), with the
   piecewise derivative, the lowering, tests and docs. Defaults
   unchanged. *Done in pull request #219.* As planned, with these notes:
   - the spelling in Python is `volume=True` on `InteriorProduct` and
     `LieDerivative` and `ratio_neighbourhood=` on `ExtrusionScheme`;
     the scheme names get `-ratio-star` and `-ratio-block`;
   - the volume carrier takes the path of `geometric_carrier` on mapped
     grids, and that path of a flux velocity now lowers to the stencil
     representation (both for the volume form and for plain schemes);
   - the volume carrier with a reference state is left out (added since:
     section Q);
   - `Reconstruction::Upwind` gets no limiter in the library, so every
     bound holds for it at velocity order 2 only: its higher-order product
     correction is not clipped. *Clipped since (section Q).*
2. **Smooth extrema, and the study with the library.** The study driver
   gains the limiter tokens; the three relaxations of F.2 are measured
   and one is added; `FINDINGS.md` sections 1 and 2. *Done in pull request
   #220*, with these notes:
   - the new value reads five cells along the axis, so the stencil width of
     its schemes is at least 3; next to walls without exterior values and
     next to cells without carrier the bounds stay strict;
   - `ratio_relaxation` must be at least `1 / (3 c)`, `c` the band, or smooth
     extrema are clipped all the same (measured: the order is lost at 0.25);
     the default 0.5 stays;
   - the kernel and its lowering share one function, so values, both
     derivatives and the compiled statements agree;
   - `Relaxed` without global bounds turned out to be the unlimited scheme in
     practice, which the user guide now says.
3. **0-forms.** `FaceBound::Monotone`, the local extremum diminishing
   `L_X f` on both complexes with inflow data, and the study of its
   relaxation. *Done in pull request #221*, with these notes:
   - the study found a relaxation that keeps the order and the limiter (F.2),
     added as a second value, `FaceBound::SmoothExtrema` (Python
     `SMOOTH_EXTREMA`, names `-monotone` and `-monotone-smooth`); it needs
     `ratio_relaxation >= 1 / (2 kappa)`;
   - the derivatives reach the inflow data on both complexes, which needed the
     missing data derivatives of `i_X d` on the dual complex: every scheme
     has them now, limited or not;
   - extrusions by a flux on periodic mapped grids lower to the stencil
     representation for every scheme, so the bounded 0-forms do there too; at
     walls `i_X` of primal-hosted forms lowers and the Lie derivative stays
     one node, as for every scheme (`TODO.md`);
   - on the dual complex the bound has a gap where the normal velocity
     changes sign between an outflow wall and the first vertex inside
     (closed in step 5).
4. **`FluxLimiter`.** Pull request #214 already has the factors, the
   outflow, the upwind and WENO face values and the extrema over the face
   neighbours. Three pull requests extend it: (a) the limited flux as one
   operator of the density, the two fluxes and the time step, a node of
   expression graphs with its derivative in every input, `blend()` (the
   factors as such a node) and the contract tests; (b) carriers, so
   that tracers are limited consistently with a mass flux; (c)
   `LieOptions::flux_limiter`, the options of section G measured, the
   benchmarks up to the full CFL number, the sixth-order product with
   bounds, the example. *Part (a) done in pull request #227*, with
   these notes:
   - the operator is a class of its own, `LimitedFlux` (`FluxLimiter` keeps its
     interface and gains `factors()` on expressions); it expands into a graph of
     stencil operators, so every derivative follows from the statements;
   - the time step is an input of the graph (a scalar expression, or a number of a
     `GlobalSpace`) instead of a form held by reference;
   - a cell has one pair of bounds for all axes, so the neighbourhood is `Star`
     or `Block`, and the widening of `Relaxed` and `SmoothExtrema` is the largest
     of the axes; both keep all of a resolved wave in 1D to 3D (16 cells per
     wavelength, relaxation 0.5);
   - measured: at the full CFL number the local range leaves the accurate flux
     little room (none for monotone data on a line, where the donor-cell step
     is a shift), so (c) has to compare the classical bounds there;
   - the range before the step does not see inflow data, and in flows
     that compress it needs the volume as a carrier: the carrier goes to (b);
   - the adjoint in the time step sums over the grid node by node, as for every
     number of a `GlobalSpace`; everything else runs as generated kernels.

   *Part (b) done in pull request #228*, with these notes:
   - the carrier is a flux with an optional density (`FluxCarrier`): the volume where the
     density is left out, so tracers and plain densities in flows that compress share
     one operator, differentiable in the carrier and its flux too;
   - the ratio's bounds need no condition on the divergence, only that no cell gives
     away more of the carrier than it holds before the step. A mass flux limited to a
     positive mass does not ensure that (a cell may pass on what it receives), so
     a model with nearly empty cells caps the outflow with `FluxLimiter` first;
   - inflow data in the bounds waits for statements that read exterior values
     (`TODO.md`).

   *Part (c) done in pull request #229*, with these notes:
   - `LieOptions::flux_limiter` and `time_step`; the low-order flux is the
     upwind extrusion of the physical densities (`geometric_carrier`), and the volume that the
     vector field moves is the carrier, so the range holds on mapped grids and
     in flows that compress;
   - measured (`tools/studies/local-bounds/FINDINGS.md` section 4): up to half the
     full CFL number the strict range adds 3 to 5% to the error of WENO5
     (the interval limiter 15 to 19%); near the full number it adds 42%, and
     `low_order_range` 10%, so the docs recommend that there;
   - `prelimit` and `passes` exist and are off: 1% at moderate steps, a
     second pass 16% near the full number, less than `low_order_range`;
   - the sixth-order product keeps the bounds and, with `SmoothExtrema`, is
     untouched on smooth data;
   - derivatives in the vector field through the limiter, and in the time step,
     are those of a graph written with `LimitedFlux`.
   *Addition: sources in the cells* (asked for by step 3 of GEMINA-DEC's
   `plans/bounded-transport-with-sources.md`, Chris's go on 2026-12-24). That plan had
   operators of its own for it, `BoundedFlux` and `BoundedSink`; parts (a) to (c) already have most of them, so
   the rest extends the classes that are here:
   - `FluxLimiter::limit()` takes a loss and a gain per cell into Zalesak's sums and returns the limited flux and
     sources with their factors. The derivatives of the limited amounts stay of the size of the number of faces in cells that are
     all but empty (tested down to contents of 1e-60 and 0); those of the factors do not;
   - `DonorCellFlux` is the donor-cell flux over a fixed number of substeps as one graph, for outflow numbers above
     1, with `substeps_needed()`;
   - bounds on a sum of tracers need no operator: they follow from these on the faces, value by value.

5. **Cut cells.** Mixing ratios, the volume carrier, `Monotone` and
   `FluxLimiter` on forms hosted on the dual complex of a bounded grid. *Done in
   pull request #235*, with these notes:
   - the fluxes through the wall pieces of cut cells are no values of the flux
     form, so they became densities of their own, one per bounded axis: `WallFlux`,
     the closure of the extrusion as stencil statements, which with `d F` gives the
     Lie derivative to round-off. Where walls meet on irregular layouts the closure
     interpolates the velocity along the wall and `WallFlux` takes the face's own;
   - the interval limiter is a graph too, `RatioLimitedFlux`: the flux of the carrier
     times the clipped ratio of two given fluxes. Without walls and at velocity order 2 it equals
     the extrusion with a `MixingRatio`. `LieDerivative` runs it on cut cells;
     `InteriorProduct` alone still refuses a mixing ratio there, since the wall fluxes are not
     in its result;
   - `LimitedFlux` and `FluxLimiter::factors()` take the wall fluxes and return what is left of
     them. The range of a cut cell covers the ratio of the exterior values that enter,
     read with the exterior values of the stencil language;
   - `Monotone` on a density with a carrier is `Positive`, as inside. For 0-forms the gap of step 3 is
     closed on rectilinear grids: the trace on an outflow wall is limited where its edge is upwind.
     On mapped grids it stays (`TODO.md`);
   - on mapped grids the walls have to be closed: `WallFlux` is rectilinear (`TODO.md`);
   - inflow data that jump next to a wall came out of their range: the outer part of a cut cell was the
     integral over the whole cell less that over its inner part, and quadrature errors of the two do not
     cancel at a jump. `Form::set_exterior_values()` now integrates the outer part itself;
   - everything is differentiable in every input, exterior values included.
6. **TRiSK.** `MassFluxRatioOptions::bound`, `TriskQOptions::bound`, the
   shallow water example with a thin layer. *Done in pull request #238*,
   with these notes:
   - one set of options for both, `EdgeBoundOptions`: `Positive`
     (`[0, kappa sigma_i]`) and `Local` (the interval of C.1), with the
     neighbourhoods and ratio bounds of step 1 and 2. The operators are the
     statement graphs of the stencil step that made them run their own
     statements, and the rule is written once for both (`edge_bounds.hpp`);
   - the bound of `q` holds in time steps with `QScheme::Accurate` when
     `R h` moves with the flux that `Q` gets, so with a depth ratio `Q` takes the
     limited flux; along `straight_on_primal` walls it needs
     `QWallRule::Plain`. The other rules and `EnergyConserving` limit the edge
     values without a bound of `q`;
   - the upwind side of the bound of `q` is a sign of `W F`. The operator reads it from a flux
     it holds (`TriskQOptions::flux`), so that it stays linear in `F`; the node
     reads its input and is piecewise in `F`;
   - the thickness bound covers the edges next to cut cells, where the ratio
     was 1. Where it acts there, the total circulation is not exact;
   - measured on a column falling onto a layer of 1e-3 (16 x 16, WENO5):
     without bounds every run reaches negative depths; with `Positive` every run without
     rotation finishes, with depth >= 0, exact mass and an energy
     change of the time stepper only for `EnergyConserving`; with rotation
     (`f = 2`) it takes the bound of `q` too, and `EnergyConserving`
     on `straight_on_primal` still speeds up in the thin layer until the
     admissible step vanishes (`TODO.md`).
7. **Conclusions.** Defaults (neighbourhood, relaxation), "Choosing a
   limiter", the cost table, the theory page completed, `TODO.md`
   narrowed to what stays open. *Done in pull request #247*, with these notes:
   - the default neighbourhood is `Star` in the extrusion, `EdgeBoundOptions` and
     `RatioLimitedFluxOptions`, as it was in `LimitedFluxOptions`: the guarantee and time step
     of `Axis` with 9 to 11% less error in every run, TRiSK fields included. Scheme
     names now mark `-ratio-axis` and `-ratio-block`. Models that use a mixing ratio with local bounds
     get other numbers;
   - `RatioBounds::Local` and the relaxation 0.5 stay the defaults;
   - decision 14's test is `VolumeCarrier.BackwardEulerStepsMakeNoNewExtrema`, and the theory page has the proof: with an
     interval limiter a converged backward Euler step makes no new extrema at any step size;
   - the study was run again on the `main` of 2026-12-26 with the same tables; section 5 of
     `FINDINGS.md` adds the TRiSK operators and all costs from one build;
   - the theory page is `docs/theory/bound-preserving-limiting.md`.
8. **The gaps the earlier steps left** (Chris, 2026-12-25: "make the gaps
   part of a separate final step"). Each was a case that threw or
   fell back. *Done in pull request #248*, all five closed:
   - *Open walls on mapped grids.* `WallFlux` extrapolates the physical fluxes in the coordinates of the
     reference grid and measures the inflow data by the volumes outside. The geometric carrier works on cut cells, and
     limits there use it whether it is set or not. This also corrects step 5: on mapped grids its limited fluxes of cut
     cells were off by `1 / det J`. The bounds held, but the values were wrong even where no limiter acted;
   - *Reference states with `LimitedFlux`* (`FluxReference`) and `LieOptions::flux_limiter`: the local bounds are those
     of the deviation, the flux of the reference passes whole, and at the reference state the limited
     operator is the unlimited one to round-off. Not on cut cells, where no Lie derivative took a reference then; that
     case (limits with a reference state in cells that walls cut) was done afterwards, on 2026-12-29;
   - *Inflow data in the bounds of `LimitedFlux`* and `RatioLimitedFlux` on whole cells next to walls: the exterior
     value counts where the carrier's flux enters. `LimitedFlux` on forms takes exterior values of the density and its carrier;
   - *`InteriorProduct` alone with a mixing ratio on cut cells* returns the limited flux through the faces inside, with
     what passes the walls in its bounds. The vector field has to be a flux;
   - *The outflow trace of a limited 0-form on mapped grids* is limited along the lines of the reference grid;
   - the stencil language gained `Stencil::coefficient_exterior()`, the exterior values of a coefficient.

## N. Decisions

Chris decided all 16 questions on 2026-12-23: every one as suggested. The
questions are kept as asked; the text after *Default* in each is the
decision.

1. **Scope.** All of: plain densities, neighbourhoods, smooth extrema,
   0-forms, the flux-sum limiter, cut cells, TRiSK? *Default: all, in
   the order of section M.*
2. **A time step inside a library operator.** `FluxLimiter` takes `dt`;
   time stepping itself stays in user libraries. Acceptable? *Default:
   yes, as a separate operator; the extrusion's own limiters stay free of
   the time step and stay the default.*
3. **How the time step is passed.** A scalar form in a `GlobalSpace`
   held by reference (differentiable, changed without rebuilding), or a
   plain number with a setter? *Default: the `GlobalSpace` scalar.*
4. **Spelling of the volume carrier.** `MixingRatio::volume(lower,
   upper)`, or a new `FaceBound::Local`? *Default: `MixingRatio::volume`,
   because it is the same machinery and every option applies to both
   carriers.*
5. **Default neighbourhood.** `Axis` stays the default until step 7,
   which may change it to `Star` (this changes the numbers of existing
   mixing-ratio users, GEMINA-DEC's entropy and tracers among them)?
   *Default: yes.*
6. **The Courant band** (C.3). Build it? *Default: no.*
7. **The relaxed bound.** Add the winner of F.2 as a new `RatioBounds`
   value and leave `Relaxed` as it is, or change what `Relaxed` does?
   *Default: a new value; `Relaxed` stays.*
8. **Which bound is the default.** `RatioBounds::Local` (strict, clips
   smooth extrema) stays the default of a mixing ratio? *Default: yes;
   the docs recommend the relaxed choice for smooth fields.*
9. **0-forms.** `FaceBound::Monotone` as the name, accepted on every
   degree like `Positive`, with the guarantee documented for 0-forms and
   densities only? *Default: yes.*
10. **Potential vorticity.** A proved bound for `QScheme::Accurate`
    only; for the energy-conserving `Q` the option exists and the docs
    say what is measured, not proved? *Default: yes.*
11. **Zalesak's bounds.** The values before the step over the
    neighbourhood (the same guarantee as the interval limiter) by
    default, his classical bounds as an option? *Default: yes.*
12. **Mass fixers and optimization-based limiters.** Clip and assured
    sum and QLT (Bradley et al., 2019), optimization-based transport
    (Bochev, Ridzal and Peterson, 2014): they change cell values after
    the step, not face values, so the result is no longer a face value
    times a flux and the momentum-equation adjoint of a Lie-Poisson model
    has nothing to pair with. Leave them out? *Default: out, noted in
    `TODO.md`; a later operator if wanted.*
13. **Low-order fluxes other than upwind** (a graph viscosity of
    Rusanov type, for nonlinear systems). *Default: no; the transport is
    linear in what it moves and upwind is its least diffusive bound
    preserving flux.*
14. **Implicit and non-SSP steppers.** Guarantees are stated for forward
    Euler and SSP combinations only, with one test that a converged
    backward Euler step of a time-step-free limiter keeps the global
    range. Enough? *Default: yes.*
15. **GEMINA-DEC.** Its move to the new bounds (tracers, entropy, layer
    thickness) as a separate plan after steps 1 to 4? *Default: yes.*
16. **Order with step 8 of the stencil plan.** Start step 1 now in the
    `Num`-templated helpers, and merge with step 8 as it comes?
    *Default: yes.*

## O. Not in this plan

- Forms of degree `1 <= k < n` and bundle-valued forms (no maximum
  principle; B.5).
- Nonlinear invariant domains (positive internal energy or pressure in
  conserved variables, kinetic-energy-consistent limiting of momentum).
- Hodge stars: a high-order star of a bounded cochain can overshoot;
  that is a property of the star, not of transport, and the diagonal star
  is the monotone choice.
- Diffusion: the monotonicity of `d star d` with high-order stars.
- Time integrators, MOOD-style recomputation of steps, mass fixers.
- Unstructured grids (the lemma and Zalesak's limiter carry over as they
  are; the neighbourhoods become the face and vertex neighbours).

## P. References

- Zalesak, J. Comput. Phys. 31 (1979): fully multidimensional
  flux-corrected transport.
- Sweby, SIAM J. Numer. Anal. 21 (1984); Jameson, Int. J. Comput. Fluid
  Dyn. 4 (1995): TVD regions and local extremum diminishing schemes.
- Thuburn, J. Comput. Phys. 123 (1996): multidimensional flux-limited
  advection schemes.
- Schär and Smolarkiewicz, J. Comput. Phys. 128 (1996): synchronous and
  iterative flux correction.
- Suresh and Huynh, J. Comput. Phys. 136 (1997): the curvature measure.
- Zhang and Shu, J. Comput. Phys. 229 (2010): maximum-principle
  satisfying high-order schemes (global bounds by scaling).
- Skamarock and Gassmann, Mon. Wea. Rev. 139 (2011): monotonic transport
  with flux correction on C-grids.
- Lauritzen and Thuburn, Q. J. R. Meteorol. Soc. 138 (2012): mixing
  diagnostics.
- Bochev, Ridzal and Peterson, J. Comput. Phys. 257 (2014):
  optimization-based remap and transport.
- Dobrev, Kolev, Kuzmin, Rieben and Tomov, J. Comput. Phys. 356 (2018):
  sequential limiting.
- Guermond, Nazarov, Popov and Tomas, SIAM J. Sci. Comput. 40 (2018);
  Guermond, Popov and Tomas, Comput. Methods Appl. Mech. Engrg. 347
  (2019): convex limiting and relaxed bounds.
- Bradley, Bosler, Guba, Taylor and Barnett, SIAM J. Sci. Comput. 41
  (2019): communication-efficient property preservation.
- Kuzmin, Comput. Methods Appl. Mech. Engrg. 361 (2020): monolithic
  convex limiting.

## Q. What the plan left open, one pull request each

Chris, 2027-01-01: "Let's do all of them!" (the items of this plan in
`TODO.md`).

1. **The upwind reconstruction above velocity order 2.** Its face values keep
   every bound by themselves; its product correction did not, and `FaceBound`
   and `MixingRatio` were ignored without a reference state. The correction
   is now clipped as that of the other reconstructions. Notes:
   - the scheme is then nonlinear in the form, with the derivative of the
     active branch: `is_linear_in_form()` is false for the pair, and
     `fix_left()` and `lie_derivative()` throw. In 1D and for 1-forms, which
     have no correction, the operator stays linear;
   - only the correction is clipped. Clipping the face value toward the
     upwind value, which it equals, divides one round-off by another and left
     noise up to 1e-6 in the second derivatives.
2. **The volume form as a carrier with a reference state.** The deviation from
   an offset reference is reconstructed and the whole density bounded, on
   every stencil, on mapped grids and in cells cut by walls. Notes:
   - it is the clip of a ratio reference whose ratios are the reference's
     densities, except for the product correction, which is that of the whole
     density, so that without an active bound the operator is the one of the
     reference alone;
   - the bounds do not know the reference: strict local bounds clip a lake at
     rest over every extremum of the bottom. `RatioBounds::SmoothExtrema`
     keeps it where the grid resolves the extremum, with `ratio_relaxation`
     1: centered faces need the whole curvature, the default gives half.
3. **All neighbours of a 0-form.** `LimitedRate` (`LieOptions::rate_limiter`)
   clips the whole of `i_X df` at a point to what the range of all its
   neighbours allows in a step. Notes:
   - a limiter without the time step, `|R| <= kappa sum_b |u^b| / h_b` times
     the room in the range, was measured first: L1 0.293 on the rotation
     against 0.283 with the step (0.358 with `Monotone`, 0.310 with
     `SmoothExtrema`, 0.264 without a bound). It reads the velocity, holds up
     to `1 / kappa` of the step, and gains less, so it was not built;
   - a 0-form has no fluxes, so one factor per point is the exact clip: no
     low-order rate, and the bounds hold for every step;
   - exterior values count where the flow enters. Their place is found from
     the velocity, as in the limited outflow traces of `Monotone`;
   - with a reference state the bounds of all values need a second clip of
     the whole rate, after that of the deviation: the reference's own step
     can leave them.
4. **Flux limits and face values in more places.** `FaceValue` takes what
   flows in through walls from exterior values, and `NeighbourExtremum` and
   `DonorCellFlux` with it; WENO uses the cells that walls cut; TENO5 and
   limited slopes are new. Notes:
   - the cut cells need no formula of their own: they are short cells of a line
     of unequal ones. A face with its whole stencil beside it has order 5 there, up to
     the wall, and the mean of two cells is left only where one cell is upwind;
   - the distance of a face to the walls is now a table of small numbers
     instead of a field of ones, so the compiler gives walls loops of their
     own. WENO5 faces in a graph with the divergence: 0.51 to 0.21 ms on
     128^2 with walls, 2.0 to 0.69 ms on periodic 32^3. The first call of a 3D graph with walls
     takes about 1 s, its derivative and its transpose about 10 s each, as before this
     change: no compile is slow enough to need more;
   - multi-block grids do not exist yet (`TODO-block-structured-grids.md`, a
     plan under review); these operators are stencils like all others there.
5. **Nearly dry cells with rotation.** `TriskQOptions::depth_ratio` caps the
   coefficients of the energy-conserving `TriskQ` by the depth. Notes:
   - the cause is not `q = f/h` alone: in a pair of a thin and a deep edge it
     multiplies the flux of the deep one, so the thin layer feels the Coriolis
     acceleration times the ratio of the depths. A bound of `q` by its
     neighbours cannot see that;
   - the factor is symmetric in the pair, so the term still does no work. No
     friction is needed, and depths that vary by less than `kappa` between
     neighbours see no change;
   - `QScheme::Accurate` is refused. In a small model a cap per edge kept all
     but one run from blowing up, but the energy grew up to 17 times;
   - with a uniform vorticity `q R h` is the same at every vertex, a tie of
     the maximum: derivatives in the mass at a fixed `q` have a kink there,
     those with `q = eta / R h` composed do not.
