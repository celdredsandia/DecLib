# Local bounds study: findings

Study of the local bounds of transported densities and ratios
(`MixingRatio`, `RatioBounds`, `RatioNeighbourhood`). Driver:
`tests/extrusion_study.cpp` (`build/tests/declib_extrusion_study`, one rank,
Release build). Scripts: `run_extrema.sh` (sections 1 and 2),
`run_zero_forms.sh` (section 3), `run_flux_limiter.sh` (section 4) and
`run_conclusions.sh` (section 5, with `trisk_bounds.py` for the TRiSK
operators), results in `results/`. Spec tokens:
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

**Recommendation** (without a time step). `SmoothExtrema` for a 0-form with smooth extrema and
fronts; `Monotone` where the strict local minimum and maximum principle must
hold in every step.

### 3.3 The whole rate with the time step

`LieOptions::rate_limiter` (`LimitedRate`; token `fct`, as for the densities)
clips the whole of `L_X f` at a vertex to what the range `[m, M]` of all its
neighbours allows in a step: `-(M - f) / dt <= L_X f <= (f - m) / dt`. `star`
(the default) and `cube` are the neighbourhoods, `smooth` widens the range by
the steady curvature of `f` with `r = 0.5`. The runs are those of 3.2
(`zero-rate-*.txt`):

| | Rotation L1 | min | max | excursion | Deformation L1 | min | max | excursion |
|---|---|---|---|---|---|---|---|---|
| no bound | 0.2644 | -8.1e-3 | 1.004 | 1.4e-2 | 0.2838 | -7.3e-3 | 1.008 | 4.6e-2 |
| `Local`, `Star` | 0.2829 | 0 | 0.978 | 3e-18 | 0.3122 | 0 | 0.984 | 3e-18 |
| `Local`, `Block` | 0.2742 | 0 | 0.985 | 1.0e-2 | 0.3028 | 0 | 0.989 | 2.6e-2 |
| `SmoothExtrema`, `Star` | 0.2715 | -2.9e-4 | 0.986 | 1.3e-2 | 0.2944 | -3e-6 | 0.991 | 2.7e-2 |
| `SmoothExtrema`, `Block` | 0.2689 | -7.9e-4 | 0.993 | 1.3e-2 | 0.2911 | -1.1e-3 | 0.996 | 2.8e-2 |
| `FaceBound::Monotone` | 0.3580 | 0 | 0.951 | 1e-18 | 0.3758 | 0 | 0.953 | 3e-18 |
| `FaceBound::SmoothExtrema` | 0.3096 | 0 | 0.962 | 1.2e-2 | 0.3351 | 0 | 0.957 | 2.6e-2 |

- The strict bound over the star costs 7 and 10% of the L1 error, where
  `Monotone` costs 35 and 32%. It is more accurate than
  `FaceBound::SmoothExtrema`, which is no strict bound. (The excursion of
  `Block` is measured against the star.)
- The gain is that of the axes together: in 1D the star is the two neighbours
  and the strict bound has 0.0500 on the Jiang-Shu combination after one period
  (`Monotone`: 0.0509). `SmoothExtrema` has 0.0369 after one and 0.0693 after
  ten (0.0374 and 0.0765).
- At 0.95 of the full Courant number of the fastest vertex the errors of the
  rotation are 0.289 (`Star`), 0.279 (`Block`) and 0.276 (`SmoothExtrema`):
  the step may be as long as the low-order scheme allows.
- On smooth data `SmoothExtrema` has the errors of the unlimited scheme to all
  printed digits, and `Local` the orders of a strict bound, 2.4 in L1 and 1.6 in
  the maximum norm in 1D; in 2D, where a clipped region is small, 3.2 in L1.
- The widened bounds may pass 0 and 1 where a jump meets a resolved extremum
  along the other axis; `lower` and `upper` stop that.

**Cost** (`zero-rate-cost-2d.txt`, `zero-rate-cost-3d.txt`; WENO5-Z with a fixed epsilon, compiled kernels, one
core, one run):

| One application, ratio to no bound | 2D, 256^2 (1.0 ms) | 3D, 48^3 (3.0 ms) |
|---|---|---|
| `Local`, `Star` | 1.22 | 1.16 |
| `Local`, `Block` | 1.31 | 2.24 |
| `SmoothExtrema`, `Star` | 1.49 | 1.42 |
| `FaceBound::Monotone` | 2.47 | 2.28 |
| `FaceBound::SmoothExtrema` | 6.25 | 4.03 |

The clip of the whole rate runs once per vertex, those of the faces once per axis and side. The ratios of the face bounds are larger than in
3.2 because the scheme without a bound is now 2.6 times as fast as in those runs.

A variant without the time step, with the bounds `kappa sum_b |u^b| / h_b`
times `M - f` and `f - m`, was measured in a NumPy copy of these runs: 0.293
and 0.320 with the strict star. It needs the velocity and a step below
`1 / kappa` of the full one, so the library has the variant with the step only.

**Recommendation.** `LieOptions::rate_limiter` in explicit SSP methods, and the
face bounds where there is no step.

## 4. The flux limiter with the time step

`LieOptions::flux_limiter` (`LimitedFlux`) blends the upwind flux and the flux
of the scheme so that a forward Euler step of the given size keeps the density
in the range of a cell and its neighbours, up to the full CFL number (all of a
cell's volume leaves it in a step). `fct` in the files; `fct/classic` is
`low_order_range` (the values after the low-order step count for the range too),
`pass2` and `pass3` are `passes`, `pre` is `prelimit`. "Part of the full CFL
number" is the largest part of a cell's volume that leaves it in a step.

**Shapes** (100 x 100 cells, L1 error; `fct-rotation-*.txt`, `fct-deform-*.txt`):

| | Rotation 0.50 | 0.80 | 0.99 | Deformation 0.52 | 0.78 | 1.00 |
|---|---|---|---|---|---|---|
| WENO5, no limiter | 0.1766 | 0.1770 | 0.1773 | 0.2076 | 0.2086 | 0.2104 |
| interval limiter (section 1) | 0.2038 | 0.2038 | 0.2039 | 0.2464 | 0.2467 | 0.2471 |
| `fct` | 0.1827 | 0.1840 | 0.1852 | 0.2185 | 0.2298 | 0.2998 |
| `fct`, block neighbourhood | 0.1777 | 0.1789 | 0.1800 | 0.2122 | 0.2174 | 0.2343 |
| `fct`, `SmoothExtrema` | 0.1750 | 0.1756 | 0.1763 | 0.2115 | 0.2194 | 0.2908 |
| `fct`, `low_order_range` | 0.1827 | 0.1838 | 0.1848 | 0.2180 | 0.2227 | 0.2314 |
| `fct`, two passes | 0.1822 | 0.1835 | 0.1847 | 0.2178 | 0.2234 | 0.2514 |
| `fct`, three passes | 0.1821 | 0.1835 | 0.1846 | 0.2178 | 0.2232 | 0.2422 |
| `fct`, prelimited | 0.1819 | 0.1828 | 0.1839 | 0.2156 | 0.2277 | 0.2976 |
| `fct`, `low_order_range`, `SmoothExtrema` | | | 0.1763 | | | 0.2231 |
| `fct`, `low_order_range`, two passes | | | 0.1844 | | | 0.2273 |

- **Bounds.** The strict limiter leaves the range of a cell and its neighbours
  by at most 1.2e-14 in any stage of these runs. The interval limiter knows no time
  step: it leaves that range by 2.7e-4 in the rotation at 0.99, and in the deformation
  by 2.2e-3 already at 0.52 and by 0.12 and 0.25 above.
- **Up to about half the full number** the strict limiter adds 3 to 5% to the
  error of WENO5, the interval limiter 15 to 19%.
- **Near the full number** the strict range leaves the accurate flux little
  room: in the deformation the error grows by 42%. `low_order_range` brings that
  down to 10%, a second pass to 19%, a block neighbourhood to 11%. All values
  stay in `[0, 1]` with each of them, but the range of the data before the step no
  longer holds with `low_order_range` and the star is left with the block.
- **`SmoothExtrema`** has errors at the level of WENO5 (within 6%) up to 0.8. It leaves
  `[0, 1]` by up to 2.4e-3 below and 2.7e-2 above; with `lower = 0`,
  `upper = 1` it does not, at the same error.
- **More passes and prelimiting** change the error by at most 1.4% at half the full
  number. A second pass is worth 16% near the full number with the strict range,
  2% with `low_order_range`. Prelimiting never gains more than 1.4%.

**On a line** (`fct-jiangshu-*.txt`, 200 cells, one period, L1 error):

| CFL number | 0.4 | 0.5 | 0.8 | 1.0 |
|---|---|---|---|---|
| WENO5 | 0.0292 | 0.0301 | 0.0359 | 0.0429 |
| interval limiter | 0.0371 | 0.0370 | 0.0372 | 0.0422 |
| `fct` | 0.0348 | 0.0373 | 0.2183 | 0.2693 |
| `fct`, `SmoothExtrema` | 0.0276 | 0.0286 | 0.2183 | 0.2693 |
| `fct`, two passes | 0.0346 | 0.0363 | 0.1252 | 0.2693 |
| `fct`, `low_order_range` | 0.0348 | 0.0366 | 0.0485 | 0.0678 |
| `fct`, `low_order_range`, two passes | 0.0346 | 0.0363 | 0.0447 | 0.0530 |

At 1 the upwind step is a shift by one cell, so each cell already holds the value of
its neighbour and monotone data cannot take any correction within the range before the step. The
strict limiter then returns the upwind scheme in every stage of the
Runge-Kutta method, and the method is no longer a shift: the error is 6 times that of WENO5. Beyond half
the full number `low_order_range` is needed on a line.

**Smooth data** (`fct-smooth-1d.txt`, `fct-smooth-2d.txt`): `SmoothExtrema` and
`Relaxed` have the errors of WENO5 to all printed digits from 20 cells per
wavelength on, order 5. The strict range clips the extrema: order about 2.5 in
1D and 3.5 in 2D in L1, 1.7 to 1.9 in the max norm.

**3D** (`fct-deform-3d.txt`, 32^3 cells, CFL number 0.3): 0.5078 without a limiter, 0.5349 with the interval
limiter, 0.5074 with `fct`.

**Cost** (`fct-cost-2d.txt`, `fct-cost-3d.txt`; WENO5-Z with a fixed epsilon,
compiled kernels, one core, milliseconds per application, on a machine that ran other jobs, so
good to about 20%):

| | 2D, 256^2 | 3D, 48^3 |
|---|---|---|
| no limiter | 2.9 | 10.7 |
| interval limiter | 7.2 | 22.5 |
| `fct` | 14.7 | 43.0 |
| `fct`, `SmoothExtrema` | 14.9 | 46.2 |
| `fct`, `low_order_range` | 17.5 | |
| `fct`, two passes | 16.2 | |
| `fct`, prelimited | 17.6 | |

The flux limiter evaluates two fluxes and four more loops, and costs 4 to 5
times the unlimited scheme, twice the interval limiter. (Section 5 has the later, smaller numbers.)

**Recommendation.** Where the time step is known and is a forward Euler step or
a stage of an SSP method, `fct` is the more accurate limiter and the only one whose local bounds
hold up to the full CFL number. Keep the strict range for steps up to half the full number,
and set `low_order_range` above. `SmoothExtrema` with
`lower` and `upper` keeps the order on smooth data. `passes` and `prelimit` stay
off by default. The interval limiter costs less and works without a time step
(steady states, implicit methods).

## 5. TRiSK edge values, costs and conclusions

**The bounds of the TRiSK operators** (`trisk-rotation.txt`; `trisk_bounds.py shapes 100`): the shapes of section 1
in one solid-body rotation, SSP-RK3 with at most 0.45 of a cell's content leaving it in a step, as the thickness that `MassFluxRatio` (`Weno`, order 5) moves and as
the potential vorticity that `TriskQ` (`Accurate`, WENO5) moves over a uniform thickness. The excursion is the one of section 1.

| | Thickness L1 | max | excursion | Potential vorticity L1 | max | excursion |
|---|---|---|---|---|---|---|
| no bound | 0.1959 | 1.007 | 2.3e-2 | 0.2049 | 1.009 | 1.8e-2 |
| `Positive` | 0.1959 | 1.007 | 2.3e-2 | 0.2062 | 1.009 | 1.4e-2 |
| `Local`, `Axis` | 0.2508 | 0.966 | 3e-17 | 0.2653 | 0.962 | 2e-16 |
| `Local`, `Star` | 0.2237 | 0.970 | 3e-17 | 0.2358 | 0.966 | 2e-16 |
| `Local`, `Block` | 0.2145 | 0.973 | 5.3e-3 | 0.2260 | 0.969 | 5.2e-3 |
| `SmoothExtrema`, `Axis` | 0.2209 | 0.973 | 1.5e-2 | 0.2568 | 0.962 | 2.3e-3 |
| `SmoothExtrema`, `Star` | 0.2055 | 0.974 | 1.5e-2 | 0.2187 | 0.968 | 7.7e-3 |
| `SmoothExtrema`, `Block` | 0.2023 | 0.975 | 1.5e-2 | 0.2143 | 0.971 | 9.0e-3 |

The order is that of the densities in section 1. With no bound the values reach -1.2e-3 and -1.1e-3; the thickness has a layer of 0.1 below the shapes
(the table is relative to it), so that `Positive` has nothing to do there.

**Thin layers in rotation** (`trisk-thin.txt`; `trisk_bounds.py thin`): a column of depth 0.5 falls onto a thin layer, 16 x 16 cells, WENO5 depths with
`Positive`, centred edge values of the potential vorticity with `Local`, the energy-conserving `TriskQ`, SSP-RK3 with half the admissible step. The largest speed (the
waves have 2.2); a run stops at 100:

| | `depth_ratio` 0 | 1 | 2 | 4 |
|---|---|---|---|---|
| `straight_on_primal`, layer 1e-3, f = 2 | stopped | 3.1 | 4.0 | 6.4 |
| `straight_on_primal`, layer 1e-3, f = 10 | stopped | 5.7 | 4.4 | 6.3 |
| `straight_on_primal`, layer 1e-5, f = 2 | stopped | 3.4 | 3.3 | 4.1 |
| `straight_on_primal`, layer 1e-5, f = 10 | stopped | 8.2 | 8.8 | 4.0 |
| `twisted_on_primal`, layer 1e-3, f = 2 | 2.9 | 3.9 | 3.5 | 3.1 |
| `twisted_on_primal`, layer 1e-3, f = 10 | stopped | 4.0 | 3.7 | 6.4 |
| `twisted_on_primal`, layer 1e-5, f = 2 | stopped | 3.7 | 3.2 | 5.2 |
| `twisted_on_primal`, layer 1e-5, f = 10 | stopped | 5.5 | 3.6 | 4.4 |

With the cap no depth turned negative and the energy changed by at most 3.3e-3. There is no best value between 1 and 4; 2 leaves flows alone whose
depth varies by less than a factor of 2 from cell to cell. One application of `TriskQ` with centred edge values takes 0.18 ms instead of 0.07 to 0.09 on 128^2
(compiled, on a busy machine).

**Costs side by side** (`all-cost-*.txt`, `trisk-cost.txt`; WENO5-Z with a fixed epsilon, compiled kernels, one core of an idle machine,
milliseconds per application, all from one build, the smallest of four rounds):

| | 2D, 256^2 | 3D, 48^3 | relative |
|---|---|---|---|
| No limiter | 2.7 | 6.9 | 1.0, 1.0 |
| `FaceBound::Positive` | 2.8 | 7.6 | 1.1, 1.1 |
| `Global` in [0, 1] | 5.8 | 15.6 | 2.2, 2.3 |
| `Local`, `Axis` | 6.0 | 15.5 | 2.2, 2.3 |
| `Local`, `Star` | 6.9 | 20.6 | 2.6, 3.0 |
| `Local`, `Block` | 8.1 | 59.2 | 3.0, 8.6 |
| `SmoothExtrema`, `Star` | 10.4 | 29.8 | 3.9, 4.3 |
| `SmoothExtrema`, `Block` | 12.1 | 70.1 | 4.5, 10.2 |
| `LimitedFlux` | 8.4 | 25.8 | 3.1, 3.7 |
| `LimitedFlux`, `SmoothExtrema` | 11.0 | 35.4 | 4.1, 5.1 |
| `LimitedFlux`, `low_order_range` | 9.7 | 30.1 | 3.6, 4.4 |
| `LimitedFlux`, two passes | 11.3 | 33.7 | 4.2, 4.9 |
| 0-form, no limiter | 2.4 | 6.7 | 1.0, 1.0 |
| 0-form, `Monotone` | 2.4 | 6.3 | 1.0, 0.9 |
| 0-form, `SmoothExtrema` | 3.9 | 10.1 | 1.6, 1.5 |

| `trisk-cost.txt`, 256^2 | thickness | potential vorticity |
|---|---|---|
| no bound | 2.4 | 2.1 |
| `Positive` | 2.5 | 2.6 |
| `Local`, `Axis` | 3.7 | 3.6 |
| `Local`, `Star` | 4.8 | 4.7 |
| `Local`, `Block` | 7.5 | 7.4 |
| `SmoothExtrema`, `Axis` | 6.9 | 6.8 |
| `SmoothExtrema`, `Star` | 7.9 | 7.8 |
| `SmoothExtrema`, `Block` | 10.6 | 10.2 |

The interval limiters have the volume form as their carrier. The flux limiter
takes 3.1 and 3.7 times as long as the unlimited scheme and 1.2 times as long as the interval limiter, less than section 4 found on a
busy machine and an older version (4 to 5 times, and twice); we did not look for the share of each.
The 27 cells of the block make it 8.6 times as expensive as no limiter in 3D.

**Conclusions.**

- *Neighbourhood.* `Star` is the default of every limiter. It has the guarantee and the time step of `Axis` and a smaller error in every
  run (rotation 0.204 against 0.229, deformation 0.246 against 0.271, thickness 0.224 against 0.251, potential vorticity 0.236 against 0.265)
  for 1.15 times the cost in 2D and 1.3 times in 3D. `Block` is more accurate again by 3 to 5%, but what it guarantees is the wider range of the block: values left the
  range of the star by 5e-3 in the rotation of the TRiSK fields.
- *Bounds.* `RatioBounds::Local` stays the default: it is the only one whose local range holds strictly. `SmoothExtrema` is the recommendation for
  fields with smooth extrema, and `Relaxed` keeps its definition.
- *Relaxation.* The factor 0.5 stays (section 2.3).
- *Time step.* `LimitedFlux` where the operator may know the time step: it is the more accurate one, for 1.2 times the cost. The interval limiter elsewhere
  (implicit steps, steady states, TRiSK).
