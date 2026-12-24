# Local bounds study: findings

Study of the local bounds of transported densities and ratios
(`MixingRatio`, `RatioBounds`, `RatioNeighbourhood`). Driver:
`tests/extrusion_study.cpp` (`build/tests/declib_extrusion_study`, one rank,
Release build). Scripts: `run_extrema.sh` (sections 1 and 2) and
`run_zero_forms.sh` (section 3), results in `results/`. Spec tokens:
`vol` is the volume form as the carrier (no global bounds unless `01` gives
`[0, 1]`), `axis`, `star`, `cube` the neighbourhood, and `local` (the
default), `global`, `relaxed`, `smooth` the bounds.

All runs use the WENO5 preset, velocity order 2 and SSP-RK3. The shapes are
LeVeque's slotted cylinder, cone and hump, for one solid-body rotation or
one period of the time-reversing deformation. `l_r`, `l_u` and `l_o` are the
mixing diagnostics of Lauritzen and Thuburn (real mixing, range-preserving
unmixing, overshooting) in the deformation. `excursion` is the largest
distance of a cell after one Euler stage from the range of itself and its
face neighbours before the stage.

## 1. The strict bounds and their neighbourhoods

100 x 100 cells, CFL 0.4 (`rotation-density.txt`, `deform-density.txt`),
the volume carrier, no global bounds:

| | Rotation L1 | min | max | Deformation L1 | min | max | l_o |
|---|---|---|---|---|---|---|---|
| WENO5, no limiter | 0.1767 | -1.1e-2 | 1.028 | 0.2076 | -8.7e-3 | 1.046 | 5.5e-5 |
| `Local`, `Axis` | 0.2293 | 0 | 0.988 | 0.2712 | 0 | 0.973 | 0 |
| `Local`, `Star` | 0.2038 | 0 | 0.991 | 0.2464 | 0 | 0.981 | 0 |
| `Local`, `Block` | 0.1945 | 0 | 0.994 | 0.2375 | 0 | 0.984 | 0 |
| `Global` in `[0, 1]` | 0.1774 | 0 | 1.000 | 0.2140 | 0 | 0.999 | 5.5e-5 |

- The strict local bounds remove every overshoot. They cost 30% of the L1
  error with `Axis`, 15% with `Star` and 10% with `Block` in the rotation.
  The order is that of the offline study of the plan.
- `Star` keeps the range of the star in every stage (excursion `1e-16`) in
  the rotation. In the deformation the CFL number 0.4 is above the time step
  of the bound in places, and the excursion is `2e-3`; at 0.3 it is `2e-16`
  (`candidates-deform.txt`).
- With a stored carrier (`rotation-ratio.txt`, a uniform mass density, CFL
  0.25) the errors are those of the volume carrier: 0.2292 (`Axis`) and
  0.2037 (`Star`).
- Smooth data (`smooth-1d.txt`, `smooth-2d.txt`): the strict bounds converge
  at 2.4 in L1 and 1.6 in the max norm in 1D, against 5.0 without a limiter.
  At 160 cells the L1 error is 7000 times larger.

## 2. Bounds that keep smooth extrema

### 2.1 `Relaxed` is no local bound

`RatioBounds::Relaxed` widens the bounds by half the largest second
difference nearby. At a jump that is half the jump. Without global bounds
its results are those of the unlimited scheme to three digits in every run
(rotation, deformation, Jiang-Shu, 3D), undershoots included; with global
bounds they are those of `Global`. It keeps the order on smooth data because
it hardly limits.

### 2.2 The candidates

Each candidate widens the strict bounds of a cell by a measure of the second
differences `d_{k}` of the five cells around it along the axis, of the three
around it unless noted (`mn`, `mx` their smallest and largest value):

- **curvature test** (`curv`): the smallest `|d_k|` if they share a sign,
  zero otherwise (Suresh and Huynh's measure). `curv1` widens only the bound
  on the side of the curvature: the results are the same.
- **capped** (`cap`): the widening of `Relaxed`, at most a part of the size
  of the data that shrinks like `h^{3/2}` (Guermond, Nazarov, Popov and
  Tomas, 2018). A cap by the local range, as the plan had it, cannot work:
  the local range is itself `O(h^2)` at an extremum, so the cap clips it.
- **extremum switch** (`ext`): `curv1`, at most the smaller of the largest
  rise and the largest fall between neighbours among the five cells, which
  is zero on monotone data.
- **steady curvature** (`st2`, `st4`): `ext` with the smallest `|d_k|`
  replaced by a measure that also falls to zero where the curvature is not
  steady over the three cells: `max(0, (t |d|_min - |d|_max) / (t - 1))`
  with `t` = 2 or 4.

64 x 64 cells, CFL 0.3, `Star`, the volume carrier, no global bounds, factor
0.5 (`candidates-*.txt`). The kernels of the candidates that lost were not
kept, so the script does not reproduce these files; `st2` is
`RatioBounds::SmoothExtrema`.

| | Rotation L1 | min | max | Deformation L1 | min | l_o | Jiang-Shu L1 | overshoot |
|---|---|---|---|---|---|---|---|---|
| no limiter | 0.2518 | -1.3e-2 | 1.064 | 0.2898 | -1.5e-2 | 1.3e-4 | 0.0292 | 2.7e-2 |
| `Local` | 0.3056 | 0 | 0.869 | 0.3581 | 0 | 0 | 0.0371 | none |
| `Relaxed` | 0.2518 | -1.3e-2 | 1.064 | 0.2898 | -1.5e-2 | 1.3e-4 | 0.0292 | 2.7e-2 |
| curvature test | 0.2497 | -6.9e-3 | 1.060 | 0.3084 | -9.1e-3 | 3.3e-6 | 0.0276 | 1.9e-4 |
| capped | 0.2906 | 0 | 0.915 | 0.3511 | 0 | 8.3e-5 | 0.0360 | 7.5e-3 |
| extremum switch | 0.2526 | -4.4e-3 | 1.056 | 0.3131 | -7.2e-3 | 0 | 0.0278 | 3.6e-5 |
| steady, `t` = 4 | 0.2603 | -1.3e-5 | 1.034 | 0.3237 | -1.6e-3 | 0 | 0.0280 | none |
| **steady, `t` = 2** | 0.2864 | 0 | 0.911 | 0.3416 | 0 | 0 | 0.0288 | none |

On smooth data the curvature test, the extremum switch and both steady ones
give the errors of the unlimited scheme from 20 cells per wavelength on
(`candidates-smooth.txt`). The capped one reaches them only from about 300
cells in 1D and not at 80 cells in 2D (rate 2.75 in the max norm).

The two that only look at the sign of the curvature overshoot in 2D: grid
features two or three cells wide have a curvature of one sign too, and the
widening lets them grow. Asking for a steady curvature is what stops it. `t`
sets where: with `t` = 2 the widening is zero as soon as one second
difference is twice another, which on a sine wave happens below 6 to 9
cells per wavelength, depending on where the peak lies in its cell. We chose
`t` = 2, which has no undershoot or overshoot in any of these runs (`t` = 3,
tried at 100 x 100 cells and not recorded, undershoots by `2e-3` in the
rotation). The price is that extrema a
few cells wide are still clipped (the maximum 0.911 against 1.034).

### 2.3 `SmoothExtrema`

100 x 100 cells, CFL 0.4 (`rotation-density.txt`, `deform-density.txt`,
`jiangshu-*.txt`; L1, and the change from `Local` with the same
neighbourhood):

| | `Local` | `SmoothExtrema` | no limiter |
|---|---|---|---|
| Rotation, `Axis` | 0.2293 | 0.2227 (-3%) | 0.1767 |
| Rotation, `Star` | 0.2038 | 0.1872 (-8%) | 0.1767 |
| Rotation, `Block` | 0.1945 | 0.1828 (-6%) | 0.1767 |
| Deformation, `Axis` | 0.2712 | 0.2476 (-9%) | 0.2076 |
| Deformation, `Star` | 0.2464 | 0.2354 (-4%) | 0.2076 |
| Deformation, `Block` | 0.2375 | 0.2290 (-4%) | 0.2076 |
| Rotation, stored carrier, `Star` | 0.2037 | 0.1872 (-8%) | |
| Jiang-Shu, 1 period | 0.0371 | 0.0288 (-23%) | 0.0292 |
| Jiang-Shu, 10 periods | 0.0661 | 0.0499 (-25%) | 0.0544 |

- Smooth data: the errors are those of the unlimited scheme, order 5 in L1
  and in the max norm, in 1D from 20 cells and in 2D (`smooth-1d.txt`,
  `smooth-2d.txt`).
- In 1D it beats the unlimited scheme on the Jiang-Shu combination: no
  overshoot and a smaller error.
- With `Star` and `Axis` no run at 100 x 100 leaves `[0, 1]`, without global
  bounds. With `Block` the rotation has an undershoot of `6e-4`, and the 3D
  deformation at 32^3 cells (`deform-3d.txt`, `Star`) one of `1e-5`: the
  bound is the widened one, not a global one. Add `lower = 0` for a density
  that must stay nonnegative; the error stays (0.1873 against 0.1872).
- One Euler stage can leave the strict range of the star by 0.015 to 0.04
  (`excursion`; 0.024 to 0.063 without a limiter), at extrema that look
  resolved over five cells.
- Block stencils (`deform-blocks.txt`, 64 x 64): the blocks undershoot by
  `8.7e-2` without a limiter, `1e-6` with `Local` and `Block` at CFL 0.4,
  and `3.6e-3` with `SmoothExtrema`; L1 0.340 to 0.323.

**The factor** (`smooth-relaxation.txt`). At the top of a smooth extremum
the face away from the peak exports a ratio that the band `[sigma_i - c (M_i
- sigma_i), ...]` has to admit. For a parabola that needs a widening of a
third of the second difference with `c` = 1, so `ratio_relaxation` must be
at least `1 / (3 c)`. Measured: at 0.25 the order is lost (2.4 in L1, 1.6 in
the max norm), at 0.34 it is there from 80 cells on, at 0.5 and 1 from the
coarsest grid. The default 0.5 stays. (Compare errors within one file: the
time step is scaled from its coarsest grid.)

**Cost** (`cost-2d.txt`, `cost-3d.txt`; WENO5-Z with a fixed epsilon,
compiled kernels, one core, milliseconds per application):

| | 2D, 256^2 | 3D, 48^3 |
|---|---|---|
| no limiter | 3.1 | 8.3 |
| `Local`, `Axis` | 6.8 | |
| `Local`, `Star` | 7.7 | 22.7 |
| `Relaxed`, `Star` | 9.0 | |
| `SmoothExtrema`, `Star` | 11.0 | 32.3 |
| `SmoothExtrema`, `Block` | 12.9 | |

`SmoothExtrema` costs about 1.4 times `Local`, and reads one more cell on
each side where the reconstruction reads two or fewer (stencil width 3).

**Recommendation.** `SmoothExtrema` with `Star` for a density or a tracer
that has smooth extrema and fronts; `Local` where the strict local minimum
and maximum principle must hold in every step; `Global` where only the
invariant domain matters and small ripples inside it do not.

## 3. The bounds of 0-forms

A 0-form `f` is transported by `L_X f = i_X d f`: the reconstruction acts on
the 1-form `d f`, and there is no density to bound. The bounds
(`FaceBound::Monotone`, token `mono`, and `FaceBound::SmoothExtrema`, token
`peaks`) limit the slope of `f` that an axis takes at a vertex to the
interval between 0 and `kappa` times the slope of the upwind edge. Then
`dt L_X f` moves `f` towards its upwind neighbour and not past it while
`kappa dt sum_b |u^b| / h_b <= 1`. All runs have `kappa = bound_kappa = 2`.
The token `zero` puts a straight 0-form in the 1D and cost runs.

### 3.1 A widening for smooth extrema

`Monotone` clips smooth extrema: at the vertex nearest a peak the upwind
slope and the slope of the high-order scheme can have opposite signs. The
question was what to add to the interval that restores the order and keeps
the limiter where it is needed. In offline trials, a widening by first
differences of the edge slopes restored the order and removed nearly all of
the limiter in 2D; second differences of the edge slopes (the measure
`SmoothExtrema` of section 2 applied to `d f`) did not restore the order,
since the slope changes sign at first order in `h` there.

What works is the steady curvature of section 2 applied to `f` itself, that
is to the first differences `d_k` of the four edge slopes around the vertex:
the interval is widened on both sides by `kappa w` with

    w = r min(s, max(0, 2 d_min - d_max) + max(0, d_min - 2 d_max))

with `s` the smaller of the largest rise and the largest fall among the four
slopes (zero on monotone data) and `r` = `ratio_relaxation`. The bracket is
positive only where the three `d_k` share a sign and lie within a factor of
two of each other.

### 3.2 Results

Smooth data (`zero-smooth-1d.txt`, `zero-smooth-2d.txt`; L1 / max error and
the rates from the last refinement):

| | 1D, 320 cells | rates | 2D, 80 x 80 | rates |
|---|---|---|---|---|
| no bound | 5.65e-10 / 1.01e-9 | 5.0 / 5.0 | 6.84e-7 / 2.07e-6 | 5.0 / 5.0 |
| `Monotone` | 4.29e-5 / 1.13e-3 | 2.4 / 1.6 | 1.46e-3 / 2.08e-2 | 2.3 / 1.4 |
| `SmoothExtrema` | 5.65e-10 / 1.01e-9 | 5.0 / 5.0 | 6.84e-7 / 2.07e-6 | 5.0 / 5.0 |

`SmoothExtrema` has the errors of the unlimited scheme from 20 cells per
wavelength on, to all printed digits.

Shapes (`zero-rotation.txt`, `zero-deform.txt`, 100 x 100 cells, CFL 0.3;
`zero-jiangshu-*.txt`, 200 cells, CFL 0.4). `excursion` is that of a vertex
and its four neighbours:

| | Rotation L1 | min | max | excursion | Deformation L1 | min | max | l_o | excursion |
|---|---|---|---|---|---|---|---|---|---|
| no bound | 0.2644 | -8.1e-3 | 1.004 | 1.4e-2 | 0.2838 | -7.3e-3 | 1.008 | 3.3e-5 | 4.6e-2 |
| `Monotone` | 0.3580 | 0 | 0.951 | 1e-18 | 0.3758 | 0 | 0.953 | 0 | 3e-18 |
| `SmoothExtrema` | 0.3096 | 0 | 0.962 | 1.2e-2 | 0.3351 | 0 | 0.957 | 0 | 2.6e-2 |

| | 1 period L1 | overshoot | undershoot | 10 periods L1 | overshoot | undershoot |
|---|---|---|---|---|---|---|
| no bound | 0.0353 | 1.9e-2 | 1.8e-2 | 0.0616 | 3.1e-2 | 2.5e-2 |
| `Monotone` | 0.0509 | none | none | 0.1015 | none | none |
| `SmoothExtrema` | 0.0374 | none | none | 0.0765 | none | none |

- `Monotone` keeps every vertex in the range of itself and its neighbours in
  every stage, to rounding. It costs 32 to 65% of the L1 error.
- `SmoothExtrema` recovers part of that (17 and 18% above the unlimited
  error in 2D, 6 and 24% in 1D) and leaves `[0, 1]` in none of these runs.
  It is no strict bound: one stage can leave the strict range by 0.01 to 0.03
  at extrema that look resolved over five vertices.
- Block stencils (`zero-deform-blocks.txt`, 64 x 64): undershoot `6.3e-2`
  without a bound, none with `Monotone`, `7e-7` with `SmoothExtrema`.
- A 0-form has larger errors than a density of the same shapes, with and
  without a bound (0.264 against 0.177 for the rotation): its advective form
  reconstructs a derivative of data with jumps. Carrying `f` as a mixing
  ratio (section 2) is the more accurate choice where a density is at hand.

**The factor** (`zero-smooth-relaxation.txt`). For a parabola the interval
has to reach a slope of half the second difference, so `ratio_relaxation`
must be at least `1 / (2 kappa)`, that is 0.25. Measured: at 0.2 the order is
lost, at 0.26 it is there from 80 cells on, at 0.5 and 1 from the coarsest
grid. The default 0.5 stays.

**Cost** (`zero-cost-2d.txt`, `zero-cost-3d.txt`; WENO5-Z with a fixed
epsilon, compiled kernels, one core, milliseconds per application):

| | 2D, 256^2 | 3D, 48^3 |
|---|---|---|
| no bound | 3.0 | 7.8 |
| `Monotone` | 4.7 | 8.2 |
| `SmoothExtrema` | 4.5 | 11.5 |

Both cost at most 1.6 times the unlimited scheme, and neither reads more
points than WENO5 does.

**Walls.** The bound holds next to a wall too, with the inflow data among the
neighbours and the cut cells in the time step, with one exception on the dual
grid. If the normal velocity changes sign between a wall and the first
vertex inside, the edge cut by an outflow wall is an upwind edge, and its
value on the wall is extrapolated from inside: the result can leave the range
there, as it does for the plain upwind scheme.

**Recommendation.** `SmoothExtrema` for a 0-form with smooth extrema and
fronts; `Monotone` where the strict local minimum and maximum principle must
hold in every step.
