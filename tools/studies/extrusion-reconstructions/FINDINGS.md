# Extrusion reconstructions: findings

The comparison study of `plans/TODO-extrusion-reconstructions.md` (section J).
Each step of the plan adds its schemes here. Raw outputs are in `results/`,
produced by `run_baseline.sh` on an optimized build
(`-DCMAKE_BUILD_TYPE=Release`, one rank per run, `OMP_NUM_THREADS=1`);
`plot_study.py` draws the figures and `summarize_convergence.py` the rate
table.

## 1. Baseline (the schemes the library has)

Schemes: `upwind`, `centered`, `weno3`, `weno5` (the presets, epsilon
coefficient 1), the same with epsilon coefficient 0.1 (`weno3@0.1`,
`weno5@0.1`), and the WENO family with Jiang–Shu weights
(`weno:3:jiang_shu`, `weno:5:jiang_shu`).

**The WENO family reproduces the presets.** In every 1D benchmark below the
family's numbers equal the presets' to all printed digits, as
`tests/test_reconstructions.cpp` checks to round-off on every grid kind.

### 1.1 Critical points (J.1, `results/critical.txt`)

Face values of `i_X a` for Henrick, Aslam and Powers'
`sin(pi x - sin(pi x)/pi)` on [-1, 1], 10 to 320 cells, max-norm error and
rate on the finest pair:

| scheme | error at 320 | rate |
|---|---|---|
| upwind | 1.3e-2 | 1.00 |
| centered | 9.1e-5 | 2.00 |
| weno3 | 4.8e-6 | 3.02 |
| weno5 | 1.6e-9 | 5.00 |
| weno3@0.1 | 1.4e-5 | 3.03 |
| weno5@0.1 | 1.9e-9 | 5.00 |

The scaled epsilon (`weno_epsilon` times the mean squared neighbour
difference, of order h^2) keeps both WENO orders at critical points, so the
mapped and Z weights of step 2 are not needed for that purpose here; with
coefficient 0.1 WENO3 reaches its order later (2.19, 2.40, 2.90, 3.03).

### 1.2 Approximate dispersion relation (J.2, `results/spectral.txt`, `results/spectral.png`)

Sine modes on 64 cells, `phi' = h F(L_X a) / (i F(a))`. Upwind and centered
match the theory (`sin phi`, dissipation `1 - cos phi` for upwind, none for
centered). The largest `phi` with `|Re phi' - phi| < 0.01`, the largest
with dissipation `-Im phi' < 0.01`, and the dissipation at `pi/2` and `pi`
(the table's grid of wavenumbers is `pi/32` apart):

| scheme | Re within 0.01 up to | -Im below 0.01 up to | -Im at pi/2 | -Im at pi |
|---|---|---|---|---|
| upwind | 0.29 | 0.10 | 1.00 | 2.00 |
| centered | 0.29 | pi (no dissipation) | 0 | 0 |
| weno3 | 0.69 | 0.39 | 0.82 | 1.33 |
| weno5 | 0.88 | 0.69 | 0.27 | 1.21 |
| weno3@0.1 | 0.79 | 0.39 | 1.00 | 1.33 |
| weno5@0.1 | 0.79 | 0.69 | 0.29 | 1.23 |

WENO3 shows the usual kink near `phi = pi/2`, where its weights switch
substencils on a single mode. These curves are the reference for the
dispersion-optimized and TENO weights of steps 2 and 3.

### 1.3 Jiang–Shu combination (J.3, `results/jiangshu-p*.txt`, `results/jiangshu-p*.png`)

200 cells, SSP-RK3 at CFL 0.4. Errors of the cell averages; overshoot
`max(a) - 1`, undershoot `-min(a)` (negative values: inside the bounds).

After 1 period:

| scheme | L1 | Linf | overshoot | undershoot | TV increase |
|---|---|---|---|---|---|
| upwind | 2.69e-1 | 7.78e-1 | -0.47 | -0.013 | -6.47 |
| centered | 1.73e-1 | 6.80e-1 | 0.29 | 0.46 | 9.33 |
| weno3 | 6.90e-2 | 4.47e-1 | 0.018 | 0.014 | -1.21 |
| weno5 | 2.92e-2 | 4.18e-1 | 0.027 | 0.026 | 0.026 |
| weno3@0.1 | 8.34e-2 | 5.12e-1 | -0.019 | 0.006 | -1.83 |
| weno5@0.1 | 2.96e-2 | 4.17e-1 | 0.008 | 0.008 | -0.25 |

After 10 periods:

| scheme | L1 | Linf | overshoot | undershoot | TV increase |
|---|---|---|---|---|---|
| upwind | 3.29e-1 | 7.46e-1 | -0.68 | -0.19 | -7.57 |
| centered | 3.40e-1 | 1.06 | 0.09 | 0.39 | 4.85 |
| weno3 | 1.46e-1 | 6.19e-1 | -0.15 | 0.013 | -3.19 |
| weno5 | 5.44e-2 | 4.47e-1 | 0.035 | 0.037 | -0.24 |
| weno3@0.1 | 1.97e-1 | 7.04e-1 | -0.29 | 0.003 | -4.88 |
| weno5@0.1 | 5.39e-2 | 4.49e-1 | 0.020 | 0.014 | -0.70 |

WENO5 with coefficient 1 overshoots by 2.7–3.7 % (the trade-off recorded
when the scaled epsilon was chosen); coefficient 0.1 cuts that to 0.8–2 %
at the same L1 error, while WENO3 gets more dissipative with 0.1. The
epsilon options of step 2 (section G) start from these numbers.

### 1.4 Order on smooth data (J.1, `results/convergence-*.txt`, `results/convergence-summary.txt`)

`interior_convergence` for centered, WENO3 and WENO5, velocity orders 2, 4
and 6, both velocity representations, `k = 0..n`, 1D–3D, both mappings,
periodic and the four bounded layouts with inflow data (coarsest grids 32,
16 and 8 cells in 1D, 2D and 3D; three grids). The summary lists the finest
rate of `i_X alpha` and `L_X alpha` with the flux velocity and velocity
order 6.

Periodic grids, straight mapping (`i_X` / `L_X`; the twisted mapping is
alike):

| n | k | centered | weno3 | weno5 |
|---|---|---|---|---|
| 1 | 0 | – / 2.00 | – / 3.04 | – / 4.98 |
| 1 | 1 | 2.00 / 2.00 | 2.96 / 2.93 | 5.04 / 4.98 |
| 2 | 0 | – / 1.99 | – / 3.00 | – / 4.99 |
| 2 | 1 | 2.02 / 1.99 | 2.91 / 2.66 | 5.02 / 5.09 |
| 2 | 2 | 1.99 / 1.99 | 2.98 / 2.10 | 5.04 / 5.04 |
| 3 | 0 | – / 2.00 | – / 2.28 | – / 4.66 |
| 3 | 1 | 1.93 / 1.96 | 1.66 / 1.25 | 4.55 / 4.50 |
| 3 | 2 | 1.95 / 2.00 | 2.09 / 1.33 | 4.68 / 4.71 |
| 3 | 3 | 1.97 / 2.00 | 2.14 / 2.17 | 4.62 / 4.76 |

- On periodic grids every scheme has its order in 1D and 2D; in 3D (8 to
  32 cells) WENO5 is at 4.5–4.8 and WENO3 is still pre-asymptotic
  (1.3–2.3), as is the Lie derivative of 2D WENO3 (2.1–2.7): WENO3's
  weights switch over a wider range of resolutions.
- On open boxes with inflow data the walls set the rates: `i_X` of WENO5
  falls to 2–3.6 (4.5–4.9 for 3D 1-forms on these coarse grids) and of
  WENO3 to about 2; `L_X` of primal-hosted forms to 0.7–2.7. This is the
  wall closure shared by every pencil rule (fallback to lower orders next
  to the walls), so rates on open boxes will not separate the new weight
  rules; the comparisons of steps 2–6 use periodic grids for order and the
  open boxes for robustness.
- The four bounded layouts give similar rates; with the straight mapping
  the shifted-dual layout gives exactly the uniform-primal numbers (it
  moves only dual vertices, which primal-hosted forms do not read).

The full table (both mappings, every layout) is
`results/convergence-summary.txt`.

## 2. WENO weight rules (step 2)

Rules: Jiang–Shu (`weno5`, `weno3`, the presets), mapped (Henrick et al.),
Z (Borges et al.; WENO3-Z of Don and Borges), Z+ (Acker et al., lambda =
N^(-2/3)), each with the domain-mean epsilon (coefficient 1 and 0.1) and
the Z family also with the papers' fixed epsilon 1e-40
(`run_weights.sh`, `results/weights/`, figures `spectral-weno5.png`,
`spectral-weno3.png`, `jiangshu-p*-weno5.png`, `jiangshu-p*-weno3.png`,
`jiangshu-p*-epsilon.png`).

### 2.1 Critical points (`results/weights/critical.txt`)

Error at 320 cells and rate on the finest pair:

| scheme | eps coefficient 1 | 0.1 | fixed eps |
|---|---|---|---|
| weno5 (JS) | 1.6e-9, 5.00 | 1.9e-9, 5.00 | 3.2e-9, 4.89 (1e-6) |
| weno5 mapped | 4.8e-10, 5.00 | 4.8e-10, 5.00 | |
| weno5 Z | 4.8e-10, 5.00 | 4.8e-10, 5.00 | 4.8e-10, 5.00 |
| weno5 Z+ | 4.8e-10, 4.91 | 5.2e-10, 4.93 | 1.6e-9, 4.08 |
| weno3 (JS) | 4.8e-6, 3.02 | 1.4e-5, 3.03 | |
| weno3 mapped | 1.7e-6, 3.00 | | |
| weno3 Z | 1.7e-6, 3.00 | 1.7e-6, 3.00 | 1.4e-4, 2.12 |
| weno3 Z+ | 1.7e-6, 3.00 | | |

Mapped and Z cut the error by 3.4 (order 5) and 2.9 (order 3) against
Jiang–Shu. With a fixed epsilon WENO5-Z keeps its order (tau_5 handles the
critical points), Z+ drops to about 4 (its lambda term), and WENO3-Z drops
to second order, as Don and Borges report for tau_3: the domain-mean
epsilon is what keeps WENO3-Z at third order.

### 2.2 Approximate dispersion relation (`results/weights/spectral.txt`)

| scheme | Re within 0.01 up to | -Im below 0.01 up to | -Im at pi/2 | -Im at pi |
|---|---|---|---|---|
| weno5 (JS) | 0.88 | 0.69 | 0.27 | 1.21 |
| weno5 mapped | 0.98 | 0.88 | 0.18 | 1.14 |
| weno5 Z | 1.08 | 0.88 | 0.20 | 1.07 |
| weno5 Z+ | 0.98 | 0.88 | 0.21 | 1.04 |
| weno5 Z, fixed eps | 0.98 | 0.88 | 0.23 | 1.07 |
| weno5 Z+, fixed eps | 1.08 | 1.08 | 0.23 | 0.96 |
| weno3 (JS) | 0.69 | 0.39 | 0.82 | 1.33 |
| weno3 mapped | 0.79 | 0.49 | 0.63 | 1.33 |
| weno3 Z | 0.69 | 0.49 | 0.63 | 1.33 |
| weno3 Z+ | 0.69 | 0.49 | 0.71 | 1.33 |

Every new rule widens the band of resolved wavenumbers (dissipation below
0.01 up to kh = 0.88 instead of 0.69 at order 5); Z+ with a fixed epsilon
is the least dissipative.

### 2.3 Jiang–Shu combination (`results/weights/jiangshu-p*.txt`)

200 cells, SSP-RK3 at CFL 0.4; L1 error / overshoot after 1 and 10 periods:

| scheme | 1 period | 10 periods |
|---|---|---|
| weno5 (JS) | 2.92e-2 / 2.7 % | 5.44e-2 / 3.5 % |
| weno5 mapped | 2.67e-2 / 5.3 % | 4.78e-2 / 4.6 % |
| weno5 Z | 2.62e-2 / 4.4 % | 4.77e-2 / 4.3 % |
| weno5 Z+ | 2.55e-2 / 4.0 % | 4.72e-2 / 4.2 % |
| weno5 JS, eps 1e-6 | 3.15e-2 / 0.09 % | 5.67e-2 / 2.0 % |
| weno5 Z, eps 1e-40 | 2.56e-2 / 0.02 % | 4.40e-2 / 1.6 % |
| weno5 Z+, eps 1e-40 | 2.41e-2 / 0.02 % | 3.70e-2 / none |
| weno5 JS, coefficient 0.1 | 2.96e-2 / 0.8 % | 5.39e-2 / 2.0 % |
| weno5 mapped, coefficient 0.1 | 2.48e-2 / 2.2 % | 4.72e-2 / 3.6 % |
| weno5 Z, coefficient 0.1 | 2.38e-2 / 0.6 % | 4.50e-2 / 3.3 % |
| weno5 Z+, coefficient 0.1 | 2.29e-2 / 0.9 % | 4.20e-2 / 3.1 % |
| weno3 (JS) | 6.90e-2 / 1.8 % | 1.46e-1 / none |
| weno3 mapped | 5.36e-2 / 3.9 % | 1.06e-1 / 3.4 % |
| weno3 Z | 5.40e-2 / 3.9 % | 1.06e-1 / 3.2 % |
| weno3 Z+ | 5.60e-2 / 2.8 % | 1.12e-1 / none |
| weno3 Z, eps 1e-40 | 7.67e-2 / none | 1.97e-1 / none |
| weno3 JS, coefficient 0.1 | 8.34e-2 / none | 1.97e-1 / none |
| weno3 Z, coefficient 0.1 | 6.32e-2 / 1.9 % | 1.20e-1 / none |

(Undershoots follow the overshoots; see the files.) The rules that resolve
more wavenumbers also overshoot more with the domain-mean epsilon, because
that epsilon, of the size of the smooth part's squared differences, pulls
the weights next to a discontinuity towards the linear ones. The Z weights
do not need it: with the fixed epsilon WENO5-Z and WENO5-Z+ have both the
lowest errors (Z+ 32 % below Jiang–Shu after 10 periods) and the smallest
overshoots. At order 3 the trade-off reverses: WENO3-Z needs the
domain-mean epsilon for its order, and with it gains 22–27 % in L1 at the
cost of 3–4 % overshoot.

### 2.4 Order on smooth data (`results/weights/convergence-*.txt`, `results/weights/convergence-summary.txt`)

Periodic grids, flux velocity, velocity order 6, finest rates
`i_X` / `L_X` (coarsest grids 32, 16, 8 cells in 1D, 2D, 3D):

| n | k | weno5 | mapped | Z | Z+ | Z fixed eps | weno3 | weno3 mapped | weno3 Z |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 5.04/4.98 | 5.29/5.43 | 5.29/5.43 | 5.17/5.10 | 5.29/5.43 | 2.96/2.93 | 3.02/3.11 | 3.02/3.12 |
| 2 | 2 | 5.04/5.04 | 5.08/4.87 | 5.00/4.88 | 4.94/4.62 | 5.00/5.14 | 2.98/2.10 | 3.97/3.72 | 3.97/3.70 |
| 3 | 1 | 4.55/4.50 | 5.68/5.53 | 5.06/5.00 | 5.40/4.94 | 5.20/5.02 | 1.66/1.25 | 2.00/1.64 | 2.11/1.69 |
| 3 | 3 | 4.62/4.76 | 5.73/5.69 | 5.01/5.14 | 5.24/4.41 | 5.14/5.26 | 2.14/2.17 | 2.33/2.44 | 2.33/2.49 |

On the coarse grids where Jiang–Shu is still pre-asymptotic (3D, and 2D at
order 3) the mapped and Z weights already have their order; Z+ lags a
little in the Lie derivative. On the open box the walls set the rates as in
section 1.4, and the new rules fall back to Jiang–Shu at the faces next to
the walls, so all rules give the same wall-limited rates there.

### 2.5 Summary for the later steps

- Order 5: Z or Z+ with the fixed epsilon is the best of these rules on
  every measure here (order at critical points for Z, resolution, error and
  overshoot); mapped is dominated by Z (same accuracy, more overshoot,
  costlier). Z+ with the fixed epsilon is the least dissipative and the
  most accurate on the Jiang–Shu test but loses its order at critical
  points.
- Order 3: Z (or mapped) with the domain-mean epsilon is clearly better
  than Jiang–Shu on smooth data and in L1, with more overshoot; the fixed
  epsilon is not an option at order 3.
- The epsilon question in `TODO.md` now has the evidence for every rule;
  defaults stay as they are until step 9 (decision N.4).

## 3. TENO, WENO-CU6 and the sixth-order product (step 3)

Schemes: TENO5, TENO6, TENO8 (Fu, Hu and Adams) with the sharp cutoff,
the smooth cutoff (steepness 2, 4, 8) and the adaptive cutoff (TENO-A,
Fu et al. 2018), and WENO-CU6 (Hu, Wang and Adams), each with the
domain-mean epsilon (coefficient 1), the fixed epsilon 1e-40 and a tiny
domain-mean coefficient 1e-30 (`run_teno.sh`, `results/teno/`, figures
`spectral-*.png`, `jiangshu-p*-teno.png`, `-tiny.png`, `-adaptive.png`,
`-cutoff.png`). Cutoffs CT = 1e-5 (TENO5), 1e-7 (TENO6), 1e-8 (TENO8).

### 3.1 Critical points (`results/teno/critical.txt`)

Error at 320 cells and rate on the finest pair, the same for every cutoff
and epsilon variant:

| scheme | error | rate |
|---|---|---|
| TENO5 | 4.8e-10 | 5.00 |
| TENO6 | 8.6e-12 | 6.00 |
| TENO8 | 1.5e-12 (160 cells) | 7.98 (then round-off) |
| WENO-CU6 | 8.6e-12 | 6.00 |
| WENO5 (JS) | 1.6e-9 | 5.00 |
| WENO5-Z, fixed eps | 4.8e-10 | 5.00 |

The TENO sensors switch no candidate off at the critical points: every
scheme keeps its full order there, the fixed epsilon included.

### 3.2 Approximate dispersion relation (`results/teno/spectral.txt`)

| scheme | Re within 0.01 up to | -Im below 0.01 up to | -Im at pi/2 | -Im at pi |
|---|---|---|---|---|
| TENO5 | 1.08 | 0.88 | 0.13 | 1.07 |
| TENO6 | 1.08 | 1.77 | 0.00 | 0.00 |
| TENO8 | 1.28 | 1.67 | 0.00 | 0.33 |
| WENO-CU6 | 0.98 | 1.37 | 0.04 | 0.43 |
| TENO5-A | 1.08 | 0.88 | 0.13 | 1.07 |
| TENO6-A | 1.08 | 1.87 | 0.00 | 0.00 |
| TENO8-A | 1.28 | 1.77 | 0.00 | 0.33 |
| WENO5-Z, fixed eps | 0.98 | 0.88 | 0.23 | 1.07 |

TENO6 keeps the linear sixth-order central scheme (no dissipation) up to
kh = 1.77 and switches to the upwind candidates above; TENO8 has a slightly
negative dissipation (-Im down to -0.003) between kh = 1.4 and 1.6, where
its linear weights are a central-biased eighth-order scheme. WENO-CU6
adds a little dissipation everywhere. The adaptive cutoff widens the
non-dissipative band by one wavenumber.

### 3.3 Jiang–Shu combination (`results/teno/jiangshu-p*.txt`)

200 cells, SSP-RK3 at CFL 0.4; L1 error / overshoot:

| scheme | eps | 1 period | 10 periods |
|---|---|---|---|
| TENO5 | domain mean | 2.67e-2 / 6.8 % | 4.76e-2 / 5.2 % |
| TENO6 | domain mean | 2.68e-2 / 11 % | 3.82e-2 / 7.6 % |
| TENO8 | domain mean | 1.83e-2 / 6.1 % | 3.35e-2 / 5.6 % |
| WENO-CU6 | domain mean | 2.57e-2 / 12 % | 3.82e-2 / 8.1 % |
| TENO5 | 1e-40 | 2.28e-2 / 0.008 % | 3.98e-2 / 4.0 % |
| TENO6 | 1e-40 | 1.87e-2 / 1.5 % | 3.03e-2 / 0.08 % |
| TENO8 | 1e-40 | 1.55e-2 / 1.1 % | 2.77e-2 / 0.6 % |
| WENO-CU6 | 1e-40 | 1.86e-2 / 0.8 % | 3.14e-2 / 0.7 % |
| TENO6 | 1e-30 x mean | 1.87e-2 / 1.6 % | 3.03e-2 / 0.03 % |
| TENO8 | 1e-30 x mean | 1.55e-2 / 0.9 % | 2.77e-2 / 0.7 % |
| WENO5 (JS) | domain mean | 2.92e-2 / 2.7 % | 5.44e-2 / 3.5 % |
| WENO5-Z | 1e-40 | 2.56e-2 / 0.02 % | 4.40e-2 / 1.6 % |

The domain-mean epsilon is wrong for TENO and WENO-CU6: it makes the
smoothness sensor see the step as smooth and keeps the central
candidates, so they overshoot by 6–12 %. With a tiny epsilon they are the
most accurate schemes so far: TENO6 is 31 % and TENO8 37 % below WENO5-Z
(fixed epsilon) in L1 after 10 periods, with overshoots below 1 %. A
coefficient of 1e-30 times the domain mean gives the same numbers as the
fixed 1e-40 and stays scale invariant. Sharp against smooth cutoff, the
steepness (2, 4, 8) and the adaptive cutoff change L1 by less than 1 %.

### 3.4 Order on smooth data, and the sixth-order product (`results/teno/convergence-*.txt`, `results/teno/convergence-summary.txt`)

Periodic grids, flux velocity, velocity order 6, finest rates
`i_X` / `L_X` (coarsest grids 32, 16, 8 cells in 1D, 2D, 3D), straight
forms (twisted forms give the same rates):

| n | k | TENO5 | TENO6 | TENO8 | WENO-CU6 | WENO5 |
|---|---|---|---|---|---|---|
| 1 | 1 | 5.29/5.43 | 6.00/5.99 | 6.00/5.99 | 6.00/5.99 | 5.04/4.98 |
| 2 | 1 | 4.98/4.96 | 5.99/5.97 | 7.55/6.01 | 5.99/5.96 | 5.02/5.07 |
| 2 | 2 | 5.00/4.99 | 5.97/5.96 | 5.97/6.05 | 5.97/5.96 | 5.04/5.09 |
| 3 | 1 | 4.78/4.92 | 5.81/5.83 | 7.60/6.67 | 5.95/6.17 | 4.55/4.54 |
| 3 | 2 | 4.89/4.93 | 5.84/5.88 | 6.70/6.28 | 6.02/6.02 | 4.68/4.77 |
| 3 | 3 | 4.90/4.90 | 5.87/5.92 | 6.65/6.86 | 5.87/6.21 | 4.62/4.78 |

Velocity order 6 now also means a sixth-order product of the velocity and
the reconstructed form on pencil stencils. With velocity order 4 (and the
fourth-order product) TENO6 gives 4.0/4.0 in 1D and 4.2/4.1 for 2D k = 2
(3D is still pre-asymptotic at about 5 on these grids); with velocity
order 6 every row reaches 6, k >= 2 included, which the fourth-order
product would cap at 4. TENO8 is capped
at 6 by the product in 1D and for k >= 2 (and by the velocity, order 6)
and shows 7.5 only where the reconstruction error still dominates.

On the open box the walls set the rates for every scheme, as in sections
1.4 and 2.4: TENO5, TENO6 and WENO-CU6 fall back to WENO5 (Jiang–Shu) near
the walls and give its rates. TENO8 falls back to WENO7 (Jiang–Shu, r = 4)
there; its errors are 3–100x smaller than the others' on the finest grids,
but its rates on these coarse grids are erratic (3D k = 3: 6.9 then 1.0
for `i_X`), so its wall behaviour needs a look before step 9 keeps it.

### 3.5 Summary for the later steps

- TENO6 (or TENO8) with a tiny epsilon is the best scheme measured so
  far: full order at critical points, no dissipation up to kh ~ 1.8, and
  the lowest L1 errors with overshoots below 1 %. WENO-CU6 comes close at
  a lower cost than TENO8; TENO5 has the lowest one-period overshoot but
  loses after many periods.
- The cutoff variants (sharp, smooth, steepness, adaptive) do not matter
  on these tests; the smooth one is there for the exact Jacobian (step 8).
- TENO and WENO-CU6 must not use the domain-mean epsilon. Their defaults
  stay as the WENO ones until step 9 (decision N.4); the study specs pass
  `eps=1e-40` or `@1e-30`.
- The sixth-order product makes velocity order 6 sixth order on pencils
  for every degree; blocks keep the fourth-order product until step 7,
  and so do schemes with a face bound (clipping the sixth-order terms near
  vacuum broke the mixing-ratio cell bounds in 3D).

## 4. Adaptive order, multi-resolution and order 7 (step 4)

Schemes: the adaptive-order family of order 5 on the big stencil -2..2
(`Reconstruction::AdaptiveOrder`): WENO-AO(5,3) (Balsara, Garain and Shu
2016, gamma_Hi = gamma_Lo = 0.85), CWENO-Z (Cravero et al. 2017,
gamma_Hi = 0.75, parabolas 1:2:1, tau = |beta_1 - beta_3|), WENO-ZQ (Zhu
and Qiu 2016, gamma_Hi = 0.98, two 2-cell lines) and the 1D
multi-resolution WENO (Zhu and Shu 2018, nested stencils of 1, 3, 5 cells);
WENO7 with Jiang–Shu, mapped, Z and Z+ weights (tau_7 = |beta_0 + 3 beta_1
- 3 beta_2 - beta_3|) and TENO7 (the four WENO7 candidates, tau_7, CT =
1e-7). Each with the domain-mean epsilon, some with the fixed 1e-40 and
the tiny coefficient 1e-30 (`run_ao.sh`, `results/ao/`, figures
`spectral-*.png`, `jiangshu-p*-ao.png`, `-ao-fixed.png`, `-order7.png`,
`-best.png`).

**Multi-resolution indicators.** The first runs measured the indicators of
the hierarchical polynomials p_2 = (q_2 - g_12 q_1)/g_22 and p_3, as the
block stencils did. Their derivatives differ from beta_1's by 21 % at
leading order (p_2' = 1.1 q_2'), so tau ~ h^4 and the weights leave the
linear ones at O(h^2): the 1D 0-form Lie derivative fell to 4.27 then 3.65
(32-64-128 cells), and so did the block stencils' WENO5. With the
indicators of q_2 and q_3 both give 4.97/4.97. Both now measure q_l
(`tests/test_adaptive_order.cpp`, `MultiResolutionIndicators`).

### 4.1 Critical points (`results/ao/critical.txt`)

| scheme | error at 320 | rate |
|---|---|---|
| WENO-AO, CWENO-Z, WENO-ZQ, MR-WENO | 4.8e-10 | 5.00 |
| WENO7 mapped, Z, Z+, TENO7 | 2.5e-13 | 6.99 |
| WENO7 (JS) | 2.9e-13 | 6.94 |
| WENO5 (JS) | 1.6e-9 | 5.00 |
| WENO5-Z, fixed eps | 4.8e-10 | 5.00 |

Every scheme keeps its order at critical points with every epsilon
variant; WENO-ZQ and MR-WENO with the fixed epsilon are erratic below 80
cells (rates 5.7-8.1) and settle at 5.00. The adaptive-order errors equal
WENO5-Z's: on smooth data all of them give the quintic of -2..2.

### 4.2 Approximate dispersion relation (`results/ao/spectral.txt`)

| scheme | Re within 0.01 up to | -Im below 0.01 up to | -Im at pi/2 | -Im at pi |
|---|---|---|---|---|
| WENO-AO | 1.08 | 0.88 | 0.22 | 1.38 |
| CWENO-Z | 1.08 | 0.88 | 0.16 | 1.07 |
| WENO-ZQ | 1.08 | 0.88 | 0.23 | 1.48 |
| MR-WENO | 0.98 | 0.88 | 0.22 | 1.37 |
| WENO7 (JS) | 0.98 | 0.88 | 0.26 | 1.05 |
| WENO7 mapped | 1.08 | 1.08 | 0.17 | 1.03 |
| WENO7-Z | 1.28 | 1.18 | 0.13 | 0.91 |
| WENO7-Z+ | 1.37 | 1.28 | 0.14 | 0.78 |
| TENO7 | 1.28 | 1.18 | 0.06 | 0.91 |
| WENO5-Z, fixed eps | 0.98 | 0.88 | 0.23 | 1.07 |

The adaptive-order schemes have the band of WENO5 (their linear scheme is
the same upwind quintic) and, except CWENO-Z, more dissipation at the grid
scale, where they drop to the parabolas or lines. WENO7 widens the
dissipation-free band to 1.2-1.3 with Z, Z+ and TENO weights, less than
TENO6 (1.77) and TENO8 (1.67), whose linear schemes are central or
central-biased.

### 4.3 Jiang–Shu combination (`results/ao/jiangshu-p*.txt`)

200 cells, SSP-RK3 at CFL 0.4; L1 error / overshoot:

| scheme | eps | 1 period | 10 periods |
|---|---|---|---|
| WENO-AO | domain mean | 2.67e-2 / 6.0 % | 4.76e-2 / 4.9 % |
| CWENO-Z | domain mean | 2.61e-2 / 4.4 % | 4.76e-2 / 4.1 % |
| WENO-ZQ | domain mean | 2.66e-2 / 6.6 % | 4.76e-2 / 5.1 % |
| MR-WENO | domain mean | 2.66e-2 / 6.9 % | 4.76e-2 / 5.2 % |
| WENO-AO | 1e-40 | 2.30e-2 / 0.002 % | 4.07e-2 / 3.5 % |
| CWENO-Z | 1e-40 | 2.54e-2 / 0.005 % | 4.65e-2 / none |
| WENO-ZQ | 1e-40 | 2.57e-2 / 4.5 % | 4.53e-2 / 4.7 % |
| MR-WENO | 1e-40 | 2.60e-2 / 4.8 % | 4.67e-2 / 4.5 % |
| WENO7 (JS) | domain mean | 2.13e-2 / 4.0 % | 3.79e-2 / 4.5 % |
| WENO7-Z | domain mean | 1.97e-2 / 4.1 % | 3.64e-2 / 5.3 % |
| WENO7-Z | 1e-40 | 1.89e-2 / none | 3.09e-2 / none |
| TENO7 | 1e-40 | 1.68e-2 / 0.14 % | 3.25e-2 / 1.4 % (3.1 % under) |
| TENO6 | 1e-40 | 1.87e-2 / 1.5 % | 3.03e-2 / 0.08 % |
| TENO8 | 1e-40 | 1.55e-2 / 1.1 % | 2.77e-2 / 0.6 % |
| WENO5-Z | 1e-40 | 2.56e-2 / 0.02 % | 4.40e-2 / 1.6 % |

(The 1e-30 x mean rows equal the 1e-40 ones for WENO-AO and CWENO-Z and
are within 1 % for TENO7.) With the
domain-mean epsilon every new scheme overshoots by 4-7 %, as TENO did.
WENO-ZQ and MR-WENO compare tau with beta at different powers (tau is a
squared difference of indicators, no power on the ratio), so their
weights are not scale invariant and they overshoot by 4-5 % with the fixed
epsilon too; with the published absolute epsilons (1e-6 to 1e-10 on O(1)
data) they would sit between the two. WENO-AO with the fixed epsilon has
the lowest one-period error of the order-5 schemes (10 % below WENO5-Z)
but overshoots after ten periods; CWENO-Z stays bounded but is no more
accurate than WENO5-Z. WENO7-Z with the fixed epsilon has no overshoot at
all and is within 2 % of TENO6 after ten periods; TENO7 is less accurate
than TENO6 and undershoots.

### 4.4 Order on smooth data (`results/ao/convergence-*.txt`, `results/ao/convergence-summary.txt`)

Periodic grids, flux velocity, velocity order 6, finest rates
`i_X` / `L_X` (coarsest grids 32, 16, 8 cells in 1D, 2D, 3D), straight
forms:

| n | k | WENO-AO | CWENO-Z | WENO-ZQ | MR-WENO | WENO7-Z | TENO7 | WENO5 |
|---|---|---|---|---|---|---|---|---|
| 1 | 0 | -/4.97 | -/4.97 | -/4.97 | -/4.97 | -/6.00 | -/6.00 | -/4.98 |
| 1 | 1 | 5.29/5.43 | 5.29/5.43 | 5.29/5.43 | 5.29/5.43 | 6.00/5.99 | 6.00/5.99 | 5.04/4.98 |
| 2 | 1 | 4.99/4.97 | 4.98/4.96 | 4.98/5.58 | 4.98/5.91 | 6.99/6.86 | 6.99/6.87 | 5.02/5.07 |
| 2 | 2 | 5.01/4.99 | 5.00/4.97 | 5.00/5.04 | 5.00/5.01 | 6.98/6.90 | 6.98/6.86 | 5.04/5.09 |
| 3 | 1 | 4.91/5.00 | 4.79/4.97 | 4.85/4.44 | 4.83/4.75 | 7.44/7.59 | 6.74/6.63 | 4.55/4.54 |
| 3 | 2 | 5.02/5.07 | 4.89/4.99 | 4.90/3.64 | 4.93/4.17 | 7.34/7.34 | 6.85/6.53 | 4.68/4.77 |
| 3 | 3 | 5.00/4.92 | 4.92/4.71 | 4.91/5.77 | 4.93/5.42 | 7.36/7.90 | 6.85/6.79 | 4.62/4.78 |

The order-5 schemes give 5; WENO-ZQ and MR-WENO wander in the 3D Lie
derivative on these coarse grids (3.6-5.8; twisted forms give 4.7-5.4), the
others do not. The order-7 schemes are capped at 6 by the sixth-order
product in 1D and reach 6.5-7.9 in 2D and 3D, where the reconstruction
error still dominates; with a constant velocity WENO7 gives 7.0 in 1D
(`AdaptiveOrder.SeventhOrderWithConstantVelocity`), except the Jiang–Shu
and Z+ weights with a fixed tiny epsilon, which drop to 6 at critical
points.

On the open box the adaptive-order schemes fall back to WENO5 (Jiang–Shu)
near the walls and give exactly its numbers. WENO7 and TENO7 fall back to
WENO7 (Jiang–Shu), as TENO8 does, with the same erratic rates on the
coarse 3D grids (k = 3: 6.9 then 1.0). On finer 1D grids (128-512 cells)
the rates settle: `i_X` 3.9 and `L_X` 2.9 for WENO7-Z against 3.0 and 2.0
for WENO5, with errors 300x smaller, so the erratic numbers of TENO8 in
section 3.4 are pre-asymptotic too.

### 4.5 Summary for the later steps

- The adaptive-order family buys nothing over WENO5-Z with the fixed
  epsilon on these tests, except WENO-AO's lower one-period error (which
  it loses after ten periods by overshooting). WENO-ZQ and MR-WENO are not
  scale invariant and overshoot with either epsilon: candidates for
  removal in step 9. The adaptive-order schemes keep the WENO epsilon
  default until then (N.4).
- WENO7-Z with a fixed or tiny epsilon is the best bounded scheme so far:
  no overshoot, ten-period L1 within 2 % of TENO6 and 12 % above TENO8.
  TENO7 adds nothing over TENO6.
- The multi-resolution weights must measure the stencil polynomials q_l,
  not the hierarchical p_l (fixed on blocks too).

## 5. Limiters (step 5)

Schemes: the TVD (MUSCL) limited linear reconstruction
(`Reconstruction::Limited`) with the minmod, van Leer, monotonized central
(MC), Koren and superbee limiters; MP5 (Suresh and Huynh 1997, alpha = 4);
PPM with the extremum-preserving limiter of Colella and Sekora (2008), in
the form of McCorquodale and Colella (2011), C = 1.25; and the MP clip of
Balsara and Shu (2000) after WENO5-Z (domain-mean and fixed epsilon),
TENO6 and WENO-AO (`monotonicity_preserving`). Reference schemes: upwind,
WENO5, WENO5-Z and TENO6 with the fixed epsilon, WENO7-Z with the tiny
coefficient. `run_limiters.sh`, `results/limiters/`, figures
`spectral-tvd.png`, `spectral-mp.png`, `jiangshu-p*-tvd.png`,
`jiangshu-p*-mp.png`, `transport2d-rotation.png`, `transport2d-deform.png`;
the 2D final fields go to `results/limiters/profiles2d/`, which is not
committed (7 MB).

The limited face values are built from linear forms in the cells -2..2 by
selections (minmod, median, min, max) and products with frozen ratios, so
their weights are exact: the frozen linearization applied to the form
gives the operator (`SlopeLimiters.PicardJacobianReproducesTheOperator`).

**Walls.** With one neighbour beyond a wall the TVD slope is the
one-sided slope towards the other (linear extrapolation, the WENO3
candidate that remains), so lines stay exact. MP5 and PPM first fell back
to TVD-MC where -2..2 is not usable, which cost an order at walls (1D
`i_X` 1.8, `L_X` 1.0 against WENO5's 3.0 and 2.0); they now fall back to
WENO5 over the usable substencils and give WENO5's numbers there (and on
irregular cells, through its tables).

### 5.1 Critical points (`results/limiters/critical.txt`)

| scheme | error at 320 | rate |
|---|---|---|
| minmod, superbee | 1.8e-4 | 2.00 |
| van Leer | 9.7e-5 | 2.26 |
| MC, Koren | 4.6e-5 | 3.04 (still rising) |
| MP5, WENO5-Z-MP, WENO-AO-MP | 4.8e-10 | 5.00 |
| PPM | 2.0e-8 | 4.00 |
| TENO6-MP | 8.6e-12 | 6.00 |
| WENO5-Z, fixed eps | 4.8e-10 | 5.00 |

The MP clip never acts on these smooth data (the errors equal the
unclipped schemes'), and MP5's equal WENO5-Z's: both give the upwind
quintic. PPM is fourth order at critical points (its interface values).
The TVD limiters clip the slope in the cells next to the critical points;
MC and Koren pick the central slope elsewhere, so their errors fall faster
than h^2 while the clipped cells shrink.

### 5.2 Approximate dispersion relation (`results/limiters/spectral.txt`)

| scheme | Re within 0.01 up to | -Im below 0.01 up to | -Im at pi/2 | -Im at pi |
|---|---|---|---|---|
| minmod | 0.88 | 0.29 | 1.00 | 2.00 |
| van Leer | 0.59 | 0.39 | 1.00 | 2.00 |
| MC | 0.49 | 0.49 | 1.00 | 2.00 |
| Koren | 1.08 | 0.49 | 1.00 | 2.00 |
| superbee | 0.39 | 0.69 | 1.00 | 2.00 |
| MP5 | 1.08 | 0.88 | 0.13 | 2.00 |
| PPM | 0.69 | 0.69 | 1.00 | 2.00 |
| WENO5-Z-MP | 1.08 | 0.88 | 0.20 | 2.00 |
| WENO5-Z, fixed eps | 0.98 | 0.88 | 0.23 | 1.07 |
| upwind | 0.29 | 0.10 | 1.00 | 2.00 |

Every limiter treats the four-cell wave (kh = pi/2) as a row of extrema
and falls back to upwind there (-Im = 1), MP5 and the MP clip only at the
grid scale (kh = pi, -Im = 2). Superbee is anti-dissipative at long waves
(-Im down to -0.004 at kh 0.1-0.5): it steepens smooth profiles.

### 5.3 Jiang–Shu combination (`results/limiters/jiangshu-p*.txt`)

200 cells, SSP-RK3 at CFL 0.4; L1 error / overshoot (undershoot where it
is larger):

| scheme | 1 period | 10 periods |
|---|---|---|
| minmod | 1.15e-1 / none | 2.69e-1 / none |
| van Leer | 6.73e-2 / none | 1.77e-1 / none |
| MC | 5.52e-2 / none | 1.48e-1 / none |
| Koren | 4.50e-2 / none | 1.04e-1 / none |
| superbee | 2.70e-2 / none | 3.99e-2 / none |
| MP5 | 2.18e-2 / 0.02 % | 3.67e-2 / 0.02 % |
| PPM | 2.65e-2 / none | 5.48e-2 / none (2e-7 under) |
| WENO5-Z-MP, domain mean | 2.22e-2 / 0.01 % | 3.70e-2 / 0.02 % |
| WENO5-Z-MP, 1e-40 | 2.56e-2 / 0.02 % | 4.40e-2 / 1.6 % |
| TENO6-MP, 1e-40 | 1.83e-2 / 0.16 % | 2.98e-2 / 0.1 % |
| WENO-AO-MP | 2.19e-2 / 0.02 % | 3.67e-2 / 0.02 % |
| WENO5 (JS) | 2.92e-2 / 2.7 % | 5.44e-2 / 3.7 % |
| TENO6, 1e-40 | 1.87e-2 / 1.5 % | 3.03e-2 / 0.08 % |
| WENO7-Z, tiny | 1.89e-2 / none | 3.09e-2 / none |

The TVD limiters keep the range to round-off (also `SlopeLimiters.
StepOvershoot`); superbee is the sharpest by far and the only TVD scheme
in the range of the high-order ones after ten periods. The MP clip turns
WENO5-Z with the domain-mean epsilon (4.4 % overshoot, L1 2.62e-2) into a
nearly bounded scheme with a lower error (0.01 %, 2.22e-2), and does the
same for WENO-AO; MP5 gives the same numbers. With the fixed tiny epsilon
WENO5-Z's values already lie in the MP interval, so the clip changes
nothing (its 1.6 % after ten periods stays, also at CFL 0.2). MP5 keeps a
2e-4 overshoot at the Gaussians even at CFL 0.2 = 1/(1 + alpha): the
curvature terms of the interval let the face values pass the cell range
at smooth extrema, by design. TENO6-MP has the lowest ten-period error.

### 5.4 Order on smooth data (`results/limiters/convergence-*.txt`, `results/limiters/convergence-summary.txt`)

Finest rates `i_X` / `L_X`, velocity order 6:

- Periodic: MP5, WENO5-Z-MP 4.8-5.3 / 4.9-5.4, TENO6-MP 5.8-6.0, PPM 4.0-4.2
  in 1D and 2D (5.3-7.0 on the coarse 3D grids, pre-asymptotic). TVD
  `i_X` 0.8-3.0 in the max norm, `L_X` from -1.6 to 3.1: the clipped
  cells near the extrema move with N, and `L_X` differences face values
  whose O(h^2) errors jump there. In the 2-norm from 64 to 128 cells the
  TVD `i_X` gives 1.9-3.0 (`SlopeLimiters.Converge`).
- Open boxes (primal and dual hosted): MP5, PPM and the MP clip give
  WENO5's numbers (1D 3.0 / 2.0) through the WENO5 fallback; TVD `i_X`
  1.1-2.3 with `L_X` from -0.3 to 2.7.

### 5.5 2D transport (J.4)

100 x 100 cells, SSP-RK3 at CFL 0.4 of the largest speed, one period;
errors relative to the norms of the initial data.

**Solid-body rotation of the slotted cylinder, cone and hump (density,
`results/limiters/rotation-density.txt`):**

| scheme | L1 | L2 | min | max |
|---|---|---|---|---|
| minmod | 0.49 | 0.44 | 4e-8 | 0.77 |
| van Leer | 0.33 | 0.36 | 0 | 0.93 |
| MC | 0.28 | 0.33 | 0 | 0.99 |
| Koren | 0.25 | 0.31 | 0 | 0.99 |
| superbee | 0.145 | 0.21 | 0 | 1.000 |
| MP5 | 0.116 | 0.18 | -5.6e-3 | 1.069 |
| PPM | 0.154 | 0.21 | -5.7e-3 | 0.995 |
| WENO5-Z-MP | 0.132 | 0.19 | -7.5e-3 | 1.039 |
| WENO5-Z-MP, 1e-40 | 0.151 | 0.20 | -1.3e-3 | 1.008 |
| TENO6-MP | 0.097 | 0.16 | -0.114 | 1.083 |
| WENO-AO-MP | 0.120 | 0.18 | -1.1e-3 | 1.063 |
| WENO5 (JS) | 0.177 | 0.23 | -1.1e-2 | 1.028 |
| WENO5-Z, 1e-40 | 0.152 | 0.20 | -1.3e-3 | 1.008 |
| TENO6, 1e-40 | 0.104 | 0.16 | -0.138 | 1.138 |
| WENO7-Z, tiny | 0.116 | 0.17 | -2.3e-2 | 1.042 |
| upwind | 1.08 | 0.68 | 8e-4 | 0.55 |

In 2D the pencils are split by direction, so a face value inside its 1D
MP interval no longer bounds the update: MP5 and the MP-clipped schemes
undershoot by 0.1-0.8 % and TENO6-MP still by 11 % (TENO6 14 %). The TVD
limiters stay in range (the update is a convex combination at CFL 0.4).
`FaceBound::Positive` removes every negative value at a small cost in
L1 (MP5 0.116 -> 0.127, TENO6-MP 0.097 -> 0.114,
`rotation-density-pos.txt`).

**Swirling deformation (LeVeque 1996, T = 1.5, `deform-density.txt`):**
L1 0.20 (superbee), 0.29 (MC), 0.150 (MP5), 0.181 (PPM), 0.177
(WENO5-Z-MP), 0.119 (TENO6-MP, undershoot 8 %), 0.208 (WENO5). Mixing
diagnostics of the correlated cosine bells (Lauritzen and Thuburn 2012),
l_r / l_u / l_o:

| scheme | l_r | l_u | l_o |
|---|---|---|---|
| minmod | 2.6e-3 | 8e-7 | 0 |
| MC | 7.0e-4 | 1.9e-4 | 0 |
| superbee | 5.2e-4 | 1.1e-3 | 4e-11 |
| MP5 | 8.4e-5 | 2.8e-5 | 1.3e-6 |
| PPM | 7.2e-5 | 1.4e-5 | 0 |
| WENO5-Z-MP, 1e-40 | 1.1e-4 | 9e-6 | 0 |
| TENO6-MP | 5.3e-5 | 5.7e-6 | 1.9e-8 |
| WENO5 (JS) | 1.5e-4 | 4.1e-5 | 5.5e-5 |
| upwind | 1.0e-2 | 0 | 0 |

Superbee's compression shows as unmixing (l_u 1.1e-3, 40 times MP5's).
PPM has the cleanest mixing with no overshooting. The MP schemes have
little overshooting mixing next to WENO5 (JS, l_o 5.5e-5); WENO5-Z with
the fixed epsilon is as clean without the clip (3.6e-10), and WENO7-Z
with the tiny coefficient is nearly bounded here (L1 0.163, min -1.4e-9,
max 1.036, l_r 6.8e-5).

**Mixing ratio** (`rotation-ratio.txt`, `deform-ratio.txt`: s carried by
the non-uniform density rho = 1 + 0.5 sin(2 pi x) sin(2 pi y), q = s / rho
in [0, 1]): with `FaceBound::Positive` alone q leaves [0, 1] for every
scheme (the TVD ones included: rho and s are limited separately; superbee
max 1.14); with `MixingRatio{rho, 0, 1}` every scheme keeps q in [0, 1]
to round-off, at 25-70 % more L1 for the high-order schemes (MP5 0.133
-> 0.191) and almost none for superbee and MC.

**0-forms** (`rotation-scalar.txt`, L_X f = i_X d f): the limiters act on
the reconstructed 1-form d f, so they do not bound f: superbee overshoots
by 26 %, MC by 4 %, MP5 by 6 %, PPM by 3 %; WENO5-Z with the fixed
epsilon stays closest (min -2e-8, max 0.99). Bounded 0-form transport
needs the density form with a mixing ratio (plan B).

**1-form** (`rotation-oneform.txt`, the hump times dx + 0.5 dy, smooth):
L1 0.022 (MP5, WENO5-Z-MP, TENO6-MP), 0.026 (PPM, WENO5), 0.062
(superbee), 0.087 (MC): on smooth data the TVD clipping at extrema costs
three to four times the high-order schemes' error.

**Pencils against blocks** (`deform-blocks.txt`): WENO5 on blocks and
directional stencils gives L1 0.224 / 0.223 against 0.208 on pencils, but
undershoots by 7.6 % (pencils 0.9 %) and overshoots by 16 % (pencils
4.6 %), with six times the overshooting mixing (l_o 3.0e-4 against
5.5e-5); WENO3 likewise (5.6 % against 0.7 %). The limited
reconstructions run on pencils only (F.3 adds the block TVD scheme).

### 5.6 Summary for the later steps

- Discontinuous tracers: MP5 (or WENO5-Z-MP with the domain-mean
  epsilon, which gives the same numbers) is the best nearly bounded
  order-5 scheme, PPM the cleanest mixing with the least overshoot in
  2D; with `FaceBound::Positive` or `MixingRatio` both become bounded at
  a small cost. TENO6-MP is the most accurate but keeps large 2D
  undershoots, so it needs `FaceBound`.
- The MP clip is worth it after the domain-mean epsilon (WENO5-Z, WENO-AO)
  and changes nothing after the fixed tiny epsilon.
- TVD: superbee is the sharpest and the only one competitive on
  discontinuities, but compresses smooth data (anti-dissipation,
  unmixing); Koren is the best compromise on smooth data among the
  rest; minmod and van Leer are dominated: removal candidates in step 9,
  with MC kept as the default limiter and the robust baseline.
- 0-form transport is not bounded by any limiter (the 1-form d f is
  reconstructed); bounded tracers go through densities and the mixing
  ratio.

## 6. THINC-BVD (step 6)

Schemes: `ReconstructionOptions::bvd` after the best schemes of steps 2-5:
WENO3-Z, WENO5-Z and WENO-CU6 with the fixed epsilon 1e-40, TENO6 with
1e-40, WENO-AO (domain-mean epsilon), MC and superbee, MP5 and PPM; the
steepness beta = 1.6 (Sun, Inaba and Xiao 2016), a scan of beta for
WENO5-Z, TENO6, MC and MP5, and beta = 2 for those four. Reference:
WENO7-Z with the tiny coefficient. `run_bvd.sh`, `results/bvd/`, figures
`spectral-bvd.png`, `jiangshu-p*-bvd.png`, `transport2d-rotation.png`,
`transport2d-deform.png`; the 2D final fields go to
`results/bvd/profiles2d/` (not committed).

Each cell takes the THINC face value instead of the rule's where THINC
gives the smaller cell-wise total boundary variation (both faces of the
cell, the neighbours' face values from the same candidate, read from the
pencil shifted one cell upwind). THINC's face value is a convex
combination of the two neighbours of the upwind cell, so the frozen
weights are exact (`Bvd.PicardJacobianReproducesTheOperator`). An
independent 1D NumPy script (WENO5-Z and MC with THINC-BVD, SSP-RK3)
reproduces the C++ errors on the advected step and on the Jiang-Shu test
to 3 digits (L1 1.594e-2 against 1.593e-2 at beta 1.6, 1.692e-2 at 2),
also the blow-up after the domain-mean epsilon below.

### 6.1 Order on smooth data and critical points (`results/bvd/convergence-*.txt`, `critical.txt`)

On resolved smooth data the rule has the smaller boundary variation, so
BVD gives its base's numbers: periodic 1D/2D rates 3 (WENO3-Z), 5
(WENO5-Z, WENO-AO, MP5), 6 (CU6, TENO6), 4 (PPM), 2 in the 2-norm (TVD);
at critical points (Henrick's function) the same errors as the base from
20 cells on. Next to walls (primal and dual layouts) BVD does not run and
every variant equals its base. Exceptions: at 10 cells (critical points)
THINC is picked on under-resolved data (WENO3-Z 5.3e-2 -> 1.3e-1, MC
1.6e-1 -> 1.3e-1), and on the coarse 3D periodic grids of the convergence
driver WENO3-Z with BVD has 2.5 times the base's error (rates 1.2
against 3.4, pre-asymptotic); the order-5 and order-6 bases stay
unchanged there.

### 6.2 Approximate dispersion relation (`results/bvd/spectral.txt`)

A single resolved Fourier mode keeps the rule for the high-order bases
(the same phi' to 6 digits). After MC, THINC is picked near the extrema of
mid waves and removes most of the TVD clipping: dissipation Im phi' at
kh = 0.88 drops from -0.091 to -0.007 (WENO5-Z: -0.007).

### 6.3 Jiang-Shu combination (`results/bvd/jiangshu-p*.txt`, `beta-p*.txt`)

200 cells, CFL 0.4:

| base | L1, 1 period | with BVD | L1, 10 periods | with BVD | overshoot 10 p., BVD |
|---|---|---|---|---|---|
| WENO3-Z | 5.4e-2 | 2.8e-2 | 1.06e-1 | 4.9e-2 | none (base 3 %) |
| WENO5-Z, 1e-40 | 2.56e-2 | 1.59e-2 | 4.40e-2 | 2.74e-2 | 1.3 % |
| WENO-CU6, 1e-40 | 1.86e-2 | 1.84e-2 | 3.14e-2 | 3.05e-2 | 0.3 % |
| TENO6, 1e-40 | 1.87e-2 | 1.82e-2 | 3.03e-2 | 3.00e-2 | none |
| WENO-AO (domain eps) | 2.67e-2 | 2.01e-2 | 4.76e-2 | 9.6e-2 | **152 %** |
| MC | 5.5e-2 | 3.8e-2 | 1.48e-1 | 7.3e-2 | none |
| superbee | 2.70e-2 | 2.85e-2 | 3.99e-2 | 4.09e-2 | none |
| MP5 | 2.18e-2 | 1.47e-2 | 3.67e-2 | 2.27e-2 | 0.08 % |
| PPM | 2.65e-2 | 2.65e-2 | 5.48e-2 | 4.90e-2 | 0.04 % |
| WENO7-Z, tiny (ref.) | 1.89e-2 | | 3.09e-2 | | |

The gain comes from the square wave: where BVD keeps its edges within
one intermediate cell, Linf drops from about 0.4 to 0.16-0.26. It is
large where the base smears a jump over several cells (WENO3-Z, WENO5-Z,
MC, MP5: 30-55 %) and small where the base already keeps it within about
two cells (TENO6, CU6, PPM; superbee is compressive itself).
MP5 with BVD is the best scheme at beta = 1.6 (10 periods 2.27e-2,
against WENO7-Z's 3.09e-2).

**Steepness.** The result depends on beta in a sharply non-monotone way
(`beta-p*.txt`, L1 at 10 periods):

| beta | 1.2 | 1.4 | 1.6 | 1.8 | 2.0 | 2.2 | 2.5 | 3.0 |
|---|---|---|---|---|---|---|---|---|
| WENO5-Z | 3.0e-2 | 2.9e-2 | 2.7e-2 | 2.7e-2 | 2.7e-2 | 2.5e-2 | 2.6e-2 | 3.3e-2 (13 % over) |
| TENO6 | 3.0e-2 | 3.0e-2 | 3.0e-2 | 3.0e-2 | **1.8e-2** | 3.0e-2 | 3.0e-2 | 3.0e-2 |
| MC | 4.3e-2 | 6.0e-2 | 7.3e-2 | 9.0e-2 | 8.9e-2 | 8.9e-2 | 1.0e-1 | 1.0e-1 |
| MP5 | 2.9e-2 | 2.4e-2 | **2.3e-2** | 3.7e-2 | 3.7e-2 | 3.7e-2 | 3.7e-2 | 3.7e-2 |

The edges of the square wave either lock into a sharp travelling profile
or not, and which happens depends on beta, the base and the CFL number;
the NumPy script shows the same. A single beta is not robust; the
multi-stage selection of Deng, Shimizu and Xiao (2018, P_n T_m-BVD, two
steepnesses) is the published remedy and is not built.

**Domain-mean epsilon.** BVD amplifies the small wiggles a rule leaves
next to discontinuities when the domain-mean epsilon treats them as
smooth: after 10 periods WENO5 (JS) overshoots by 52 % (3.5 % without
BVD), WENO5-Z by 39 % (4 %), WENO-AO by 152 % (5 %). With the fixed epsilon
or the MP clip it is bounded and accurate (WENO-AO with 1e-40: 2.44e-2,
no overshoot; WENO-AO-MP: 2.31e-2). So BVD needs a fixed epsilon, the MP
clip or a limited reconstruction (stated in the docs; candidates for a
check in step 9).

### 6.4 2D transport (J.4)

100 x 100 cells, SSP-RK3 at CFL 0.4, one period.

**Solid-body rotation, density (`rotation-density.txt`):**

| scheme | L1 | with BVD | range with BVD |
|---|---|---|---|
| WENO3-Z | 0.305 | 0.101 | [-1.0e-3, 1.000] |
| WENO5-Z, 1e-40 | 0.152 | 0.097 | [-6.6e-4, 1.060] |
| WENO-CU6, 1e-40 | 0.104 | 0.103 | [-0.121, 1.128] |
| TENO6, 1e-40 | 0.104 | 0.100 | [-0.141, 1.159] |
| WENO-AO | 0.145 | 0.123 | [-0.027, 1.046] |
| MC | 0.281 | 0.122 | [0, 1.000] |
| superbee | 0.145 | 0.105 | [0, 1.000] |
| MP5 | 0.116 | 0.114 | [-1.8e-4, 1.043] |
| PPM | 0.154 | 0.146 | [-4.5e-3, 1.006] |
| WENO5-Z, beta 2 | | 0.085 | [-0.179, 1.037] |
| TENO6, beta 2 | | 0.081 | [-0.151, 1.214] |
| WENO7-Z, tiny (ref.) | 0.116 | | |

In 2D BVD helps every base that smears (WENO3-Z three times, MC 2.3
times, WENO5-Z 1.6 times, superbee 1.4 times) and keeps the TVD schemes
in range; WENO3-Z and WENO5-Z with BVD beat WENO7-Z. beta = 2 lowers L1
further but undershoots by 15-18 %.

**Swirling deformation (`deform-density.txt`):** L1 0.192 -> 0.127
(WENO5-Z), 0.328 -> 0.153 (WENO3-Z), 0.290 -> 0.167 (MC), 0.200 -> 0.156
(superbee), 0.150 -> 0.142 (MP5), 0.129 -> 0.118 (TENO6), 0.181 -> 0.172
(PPM). Mixing (l_r / l_u / l_o) stays close to the base for the order-5
and order-6 schemes (WENO5-Z 1.0e-4 / 8.6e-6 / 1.1e-10); WENO3-Z with BVD
unmixes four times more than without (l_u 6.0e-4), superbee keeps its
unmixing (1.2e-3), and PPM with BVD lowers its real mixing (7.2e-5 -> 6.0e-5).

**Mixing ratio** (`rotation-ratio.txt`, `deform-ratio.txt`): with
`FaceBound::Positive` alone the ratio leaves [0, 1] by more with BVD
(rho and s are compressed separately: MC max 1.16 against 1.01, WENO5-Z
1.10 against 1.005); with `MixingRatio` every variant keeps q in [0, 1],
and BVD lowers L1 for WENO5-Z (0.219 -> 0.207) and MC (0.286 -> 0.211),
not for MP5 or TENO6.

**0-forms** (`rotation-scalar.txt`): BVD acts on d f, so it does not bound
f either, and with MC it overshoots by 23 % (4 % without); WENO5-Z with
BVD loses the near-boundedness of the fixed epsilon (max 1.033).

**1-form** (smooth, `rotation-oneform.txt`): BVD lowers the errors by at
most 8 % (PPM 2.56e-2 -> 2.35e-2; WENO5-Z, TENO6, MP5 1-3 %, MC 5 %): THINC
is rarely picked on the smooth hump.

### 6.5 Summary for the later steps

- BVD keeps every base's order and is cheap in code (one candidate, frozen
  weights). With a fixed epsilon, the MP clip or a limiter it is the
  largest single improvement on discontinuities so far for schemes that
  smear (WENO5-Z + BVD and WENO3-Z + BVD beat WENO7-Z in 2D; MP5 + BVD is
  the best 1D scheme at the default beta).
- It must not follow the domain-mean epsilon (blow-up over long runs):
  step 9 should either make it require a fixed epsilon / MP clip, or
  document it as a hard rule.
- One steepness is fragile (results jump with beta); P_n T_m-BVD with
  two steepnesses would be the next thing to try if BVD becomes a default.
- No gain for TENO6, WENO-CU6 and PPM at beta 1.6; superbee + BVD helps in
  2D only.

## 7. Blocks and curvilinear grids (step 7a)

Step 7a puts the face bounds, mixing ratios and smooth upwind switches on
the block stencils (F.4), adds the indicator space of the nonlinear
weights on mapped grids (F.1), and runs the curvilinear benchmarks (J.7):
`run_curvilinear.sh`, results in `results/curvilinear/`.

### 7.1 Bounds and mixing ratios on blocks (`results/curvilinear/*-blocks-*.txt`)

2D, 100 x 100 cells, SSP-RK3 at CFL 0.4, one period, velocity order 4
(`/pos` = `FaceBound::Positive`, `/mr` = `MixingRatio` with the density
as carrier):

| scheme | rotation density L1 | min | max | deform ratio L1 | min | max |
|---|---|---|---|---|---|---|
| WENO5 block | 0.209 | -8.5e-2 | 1.168 | | | |
| WENO5 directional | 0.209 | -8.4e-2 | 1.165 | | | |
| WENO5 pencils | 0.177 | -1.1e-2 | 1.028 | | | |
| WENO5 block /pos | 0.186 | -5e-24 | 1.164 | 0.208 | -4e-23 | 1.164 |
| WENO5 directional /pos | 0.186 | -2e-24 | 1.165 | 0.208 | -1e-22 | 1.167 |
| WENO3 block /pos | 0.255 | -2e-19 | 1.115 | 0.264 | -6e-20 | 1.112 |
| WENO5 pencils /pos | 0.176 | 2e-17 | 1.028 | 0.213 | -4e-32 | 1.047 |
| WENO5 block /pos/mr | | | | 0.261 | -5e-22 | 0.984 |
| WENO5 directional /pos/mr | | | | 0.261 | -6e-22 | 0.985 |
| WENO3 block /pos/mr | | | | 0.306 | -2e-19 | 0.977 |
| WENO5 pencils /pos/mr | | | | 0.271 | -1e-27 | 0.973 |

Solid-body rotation of the ratio (`rotation-blocks-ratio.txt`): bounded
blocks 0.186 (positive) and 0.220 (mixing ratio, max 0.988), pencils 0.177
and 0.229, WENO3 blocks 0.255 and 0.277.

- The positivity bound removes the undershoots of the blocks (-8.5% to
  round-off) and lowers their L1 error by 11%; the overshoots (16 to 17%
  at the square's corners) stay. With the mixing ratio the ratio stays
  inside its initial range, at the usual cost in L1 (+25%).
- With the bounds the blocks catch up with the pencils: on the
  deformational flow 0.208 against 0.213 (positive) and 0.261 against
  0.271 (mixing ratio), in rotation 0.220 against 0.229 with the mixing
  ratio (0.186 against 0.177 positive). Unbounded they trail by 18% in
  rotation.
- Fixed on the way: `clip_theta` returned a negative (once -0.05) or huge
  theta when the base value was past its bound by round-off, on pencils
  as well; it is now clamped at 0. The frozen block flux is written as
  differences `u0 lam v + sum_t (u_t+ - u_t-) dlam_t v`, since the
  clipped derivative weights can be large and the sum of products
  cancelled to 1e-11 next to vacuum.
- Found by the 4-rank run: next to vacuum a block's face carrier can be a
  small difference of O(1) terms (the face beside a near-vacuum cell
  whose 5 x 5 block reaches the dense square), and the ratio weights
  `lam / rho_f` then amplify rounding by up to 1e10; the carrier
  transported as its own ratio was 1e-4 off its own fluxes, and the
  entropy bounds broke by 3e-12 after 30 steps. Beyond an amplification
  `sum |lam rho| / rho_f` of 1e6 the face now takes the upwind ratio.
  Pencils and the directional candidates never came near (their weights
  vanish on the far side of a jump).
- A uniform ratio is transported to round-off with local and relaxed
  ratio bounds on both block stencils, and with global bounds only on
  `Directional`: the multi-resolution weights of `Block` (Zhu and Shu's
  `tau / (beta + eps)` with squared `tau`) are not scale invariant, so
  `c rho` gets other weights than `rho` (test
  `MultiResolutionWeightsAreNotScaleInvariant`; for 7b).

### 7.2 Indicator space (F.1)

Physical indicators read `rho_C = alpha_C / |C|_phys` (a per-cell table
`|C|_ref / |C|_phys` times the reference density), the weights are
applied to the reference densities. Two corrections came out of the
benchmarks:

- Limiters read the reference densities. With physical ones, a uniform
  state makes every slope ratio 0/0, MC falls to first order on the
  reference densities and the uniform state on the wavy map lost two
  orders of magnitude (L1 2.2e-3 against 2.8e-5; MP5 2.7e-3 against
  2.7e-8, PPM 2.2e-3 against 4.6e-8). `Physical` now changes only the
  nonlinear weights (WENO, TENO, adaptive order, blocks).
- Physical densities of a uniform state are constant up to round-off
  (1e-15), and with a fixed tiny epsilon the weights followed the noise
  (WENO5-Z distance to its linear scheme 1.9e-3 at t = 0). The indicators
  of the general tables are quadratic forms in the values, whose
  cancellation leaves O(1e-16 scale^2): the physical densities are now
  shifted by the density next to the face, and the epsilon gets the floor
  `(1e-10 max |rho|)^2`. The test `UniformStatesGetTheLinearWeights`
  gives distances 1e-17 to 4e-12 for WENO5, WENO5-Z, TENO6, `Block`,
  `Directional`.

Orders on the smooth perturbed map (`test_indicator_space.cpp`, 32 to 64
cells): WENO5 4.4 to 4.5 in both spaces on all stencils (physical errors
up to 13% smaller on pencils), TENO6 identical (still pre-asymptotic,
2.3 and 3.3). On a vertex grid with vertices moved by up to a quarter
cell, the distance of WENO5 to its linear scheme drops from 0.19 to 0.034
(pencils), 3.6e-2 to 2.5e-5 (`Block`), 2.9e-2 to 1.8e-5 (`Directional`).

### 7.3 Curvilinear transport (J.7, `results/curvilinear/<grid>-density.txt`)

Twisted 2-form (density) transported by `X = d psi` for one period with
SSP-RK3 at CFL 0.4, velocity order 6, relative L1 error of the physical
averages: solid-body rotation of a cone and cylinder on the annulus
`r` in [1, 2] (walls, 128 cells around, 21 across), LeVeque's swirl of the
slotted cylinder, cone and hump on the wavy degree-2 map (amplitude 0.05)
and on the jittered vertex grid (quarter-cell jitter), 64 x 64 cells.

| scheme | annulus ref / phys | wavy ref / phys | jittered ref / phys | Cartesian |
|---|---|---|---|---|
| upwind | 1.44 | 1.05 | 1.00 | 0.98 |
| limited MC | 0.708 | 0.449 | 0.655 | 0.419 |
| MP5 | 0.391 | 0.230 | 0.564 | 0.213 |
| PPM | 0.467 | 0.280 | 0.652 | 0.261 |
| WENO5 | 0.536 / 0.536 | 0.317 / 0.317 | 0.654 / 0.526 | 0.290 |
| WENO5-Z, 1e-40 | 0.484 / 0.484 | 0.287 / 0.287 | 0.664 / 0.535 | 0.262 |
| TENO6, 1e-40 | 0.368 / 0.368 | 0.176 / 0.176 | 0.580 / 0.532 | 0.163 |
| WENO5 block | 0.582 / 0.582 | 0.315 / 0.315 | 0.456 / 0.487 | 0.307 |
| WENO5 directional | 0.584 / 0.584 | 0.312 / 0.312 | 0.410 / 0.409 | 0.304 |

- On smooth maps (annulus, wavy) the two spaces agree to 0.3%, and the
  errors are those of the Cartesian square times the resolution loss of
  the map (wavy +7 to 9%).
- On the jittered vertex grid every scheme loses against the Cartesian
  square, the pencils by factors 1.6 (MC) to 3.6 (TENO6). Physical indicators win 8 to
  20% for the pencil WENO and TENO schemes (WENO5 0.654 to 0.526), lose
  7% for `Block` and change nothing for `Directional`. The block stencils
  are the best schemes there (directional 0.41, against MP5 0.56): their
  least-squares polynomials average the jitter over 9 to 25 cells.

### 7.4 Uniform states (`results/curvilinear/<grid>-uniform.txt`)

The same runs from the uniform density `rho = 1`; L1 and Linf after one
period, and the largest `|L_X rho|` per area at t = 0 relative to `u/h`:

- Annulus: exact (1e-14) for every scheme: the rotation follows the
  grid lines and `det J` does not vary along them.
- Wavy map: centered 1.1e-8 (Linf), TENO6 2.3e-9, MP5 and WENO5-Z 8.9e-8,
  WENO5 3.8e-7, PPM 7.1e-7, blocks 1.7e-6, MC 2.6e-4, upwind 1.9e-2. The reference
  densities vary smoothly with `det J`, and the reconstruction error of
  that variation is the error. With physical indicators the rate at t = 0
  is the one of the linear weights (1.96e-6 like reference), but after one
  period the state has drifted by about 1e-6 and the physical indicators
  read that drift: WENO5 2.0e-5, WENO5-Z 2.1e-5, TENO6 9.2e-6 (Linf).
  `Auto` keeps the reference space on such maps.
- Jittered vertex grid: the uniform state is lost by every
  upwind-biased scheme, by O(1): upwind, MC, MP5, PPM, WENO, TENO and the
  blocks all end with densities between about 0.5 and 1.9 to 2.3 (TENO6
  from -0.76 to 2.83 with reference indicators, -0.21 to 2.33 with
  physical ones); centered stays within 1%. The reference densities of
  `rho = 1` are `|C|_phys / |C|_ref`, which jump by the jitter from cell
  to cell, and an upwind-biased face value of a jumping sequence is not
  the face's `det J`: the discrete fluxes of the uniform state no longer
  telescope. Physical indicators cannot help (the face values are still
  reconstructed from reference densities). A free-stream preserving
  variant would reconstruct the physical densities and multiply them by
  the physical flux cochain (`X` is discretely divergence free, so a
  uniform state would be exact): proposed in `TODO.md`.

### 7.5 Summary for the later steps

- The bounded and mixing-ratio paths work on both block stencils and keep
  the frozen linearizations exact; the blocks need them more than the
  pencils (undershoots 8% unbounded).
- `IndicatorSpace::Auto` (physical on vertex grids) is right for WENO and
  TENO pencils on irregular vertex grids and harmless elsewhere; it should
  stay the default in step 9 unless the free-stream preserving
  reconstruction replaces it.
- Vertex grids of irregular meshes need that free-stream preserving
  reconstruction: no indicator choice fixes the O(1) loss of the uniform
  state.

## 7b. Weight rules on blocks (step 7b)

Step 7b puts the Z weights and the TENO cutoff on the block stencils (F.2):
on the nested multi-resolution candidates of `Block` (Z:
`gamma_l (1 + (tau / (beta_l + eps))^p)`, tau the mean of
`|beta_L - beta_l|`, unsquared; TENO: the cutoff over the nested
candidates, `q_1` always kept), on the Dumbser-Kaeser candidates of
`Directional` and on the new sector candidates of `Sector` (the 2^n corner
blocks shifted by +-L along every axis, as in the finite-volume TENO of
arXiv:2105.02127; Z: `lambda_s (1 + (tau / (sigma_s + eps))^p)`, TENO:
the cutoff with the smoothest candidate kept). `run_block_weights.sh`,
results in `results/block-weights/`.

### 7b.1 Smooth data and invariance (`tests/test_block_weights.cpp`)

- Every rule keeps the linear weights on smooth data: order 5 above 4.4 in
  1D and 2D on all three stencils (sectors above 4 in 3D from 10 to 20
  cells), WENO3-Z above 2.6, and the Lie derivative above 2.5 on an open
  box with inflow data.
- With `EpsilonScale::Fixed` the Z and TENO rules are homogeneous of
  degree 1 in the data on every block stencil (factors 1e-6 to 1e5 within
  1e-12), so a uniform ratio under `RatioBounds::Global` is transported
  exactly also on `Block` (the Jiang-Shu multi-resolution rule is not
  scale invariant, section 7.1).

### 7b.2 2D transport (`results/block-weights/<case>-<stencil>.txt`)

Same setup as 7.1 (100 x 100 cells, SSP-RK3 at CFL 0.4, one period,
density). `eps=1e-40` is the fixed epsilon; without it the domain-mean
epsilon. Rotation: slotted cylinder, cone and hump; deform: the same in
the swirling deformation, with the mixing diagnostics of the correlated
tracers (`l_o` = overshooting mixing).

| scheme | rot L1 | rot min | rot max | def L1 | def min | def max | def l_o |
|---|---|---|---|---|---|---|---|
| WENO5 pencils | 0.177 | -1.1e-2 | 1.028 | 0.208 | -8.7e-3 | 1.046 | 5.5e-5 |
| WENO5-Z eps=1e-40 pencils | 0.152 | -1.3e-3 | 1.008 | 0.192 | -4.6e-3 | 1.055 | 3.6e-10 |
| TENO5 eps=1e-40 pencils | 0.127 | -2.0e-2 | 1.069 | 0.168 | -2.4e-2 | 1.094 | 1.8e-6 |
| TENO6 eps=1e-40 pencils | 0.104 | -1.4e-1 | 1.138 | 0.129 | -8.7e-2 | 1.149 | 1.0e-6 |
| WENO5 block | 0.209 | -8.5e-2 | 1.168 | 0.224 | -7.6e-2 | 1.155 | 3.0e-4 |
| WENO5-Z eps=1e-40 block | 0.246 | 1.5e-10 | 0.927 | 0.300 | -4e-22 | 0.912 | 6e-16 |
| TENO5 eps=1e-40 block | 0.231 | -6.0e-9 | 0.934 | 0.298 | -3e-21 | 0.914 | 2.4e-11 |
| WENO5-Z block | 0.214 | -5.9e-2 | 1.127 | 0.235 | -6.1e-2 | 1.108 | 3.0e-4 |
| TENO5 block | 0.211 | -7.4e-2 | 1.149 | 0.233 | -6.9e-2 | 1.128 | 3.0e-4 |
| WENO5 directional | 0.209 | -8.4e-2 | 1.165 | 0.223 | -7.6e-2 | 1.159 | 3.0e-4 |
| WENO5-Z eps=1e-40 directional | 0.209 | -8.7e-2 | 1.171 | 0.224 | -7.9e-2 | 1.160 | 3.0e-4 |
| TENO5 eps=1e-40 directional | 0.209 | -8.7e-2 | 1.164 | 0.219 | -7.9e-2 | 1.160 | 2.9e-4 |
| WENO5 sector | 0.208 | -7.7e-2 | 1.160 | 0.223 | -7.5e-2 | 1.151 | 3.0e-4 |
| WENO5-Z eps=1e-40 sector | 0.208 | -6.9e-2 | 1.164 | 0.224 | -7.7e-2 | 1.159 | 3.0e-4 |
| TENO5 eps=1e-40 sector | 0.194 | -3.3e-2 | 1.158 | 0.208 | -4.2e-2 | 1.154 | 2.3e-5 |
| WENO5-Z directional | 0.208 | -8.6e-2 | 1.172 | 0.223 | -7.7e-2 | 1.161 | 3.0e-4 |
| TENO5 directional | 0.208 | -8.5e-2 | 1.164 | 0.223 | -7.7e-2 | 1.159 | 3.0e-4 |
| WENO5-Z sector | 0.208 | -8.6e-2 | 1.172 | 0.223 | -7.7e-2 | 1.161 | 3.0e-4 |
| TENO5 sector | 0.208 | -7.2e-2 | 1.154 | 0.222 | -7.4e-2 | 1.148 | 3.0e-4 |

The TENO cutoff on sectors needs the fixed epsilon: with the domain-mean
epsilon it is the Jiang-Shu sector scheme within 1%.
Findings:

- **The corner overshoot of the blocks does not come from the candidates.**
  Directional and sector candidates with any rule overshoot by 15-17%,
  like the multi-resolution blocks with the published rule. On
  `Directional` the rules hardly matter: the central candidate (linear
  weight 1e5) wins unless a one-sided candidate is smoother by a factor
  of about 300 in `sigma`, and next to a smeared discontinuity every
  candidate reads the smeared cells around the upwind cell.
- **TENO on sectors is the best unbounded block scheme**: it halves the
  undershoot (3.3-4.2% against 7-9%), cuts the overshooting mixing `l_o`
  13x and the rotation L1 by 7%; the overshoot stays at 15-16%.
- **Z and TENO with the fixed epsilon on the multi-resolution blocks are
  bounded** (no undershoot or overshoot, `l_o` at round-off) **but clip the
  extrema** (maximum 0.91-0.93) and are 11-34% less accurate in L1: with
  an epsilon below every indicator, `q_1` takes the weight wherever the
  higher candidates curve, including at smooth extrema. They behave like a
  limiter, not like a low-dissipation WENO. With the domain-mean epsilon
  they sit between (overshoot 11-15%, L1 within 2-5% of Jiang-Shu).
- The pencils stay ahead on both counts (WENO5-Z with the fixed epsilon:
  L1 0.152 against 0.194-0.246, overshoot 0.8-5.5%).

### 7b.3 Summary for the later steps

- The block stencils need `FaceBound::Positive` and mixing ratios (7a) or
  the limited linear blocks of 7c for bounds; weight rules alone do not
  fix the corner overshoot.
- Removal candidates for step 9: Z on `Directional` and `Sector` (no
  difference from Jiang-Shu); keep TENO on `Sector` as the block scheme
  with the smallest undershoot, and the fixed-epsilon Z blocks as a
  bounded (dissipative) block option.

## 7c. Limited linear blocks and the 3D benchmark (step 7c)

Step 7c adds `Reconstruction::Limited` on `ExtrusionStencil::Block` (F.3):
the linear least-squares polynomial of the 3^n block, exact on the upwind
cell, with its gradient limited by Barth-Jespersen (bounds of the block),
Venkatakrishnan (smooth, `eps^2 = K^3 s`) or MLP-u1 (bounds of the cells
sharing each vertex), the factor taken over the 2^n vertices of the cell.
It also adds the 3D swirling deformation of LeVeque (J.5, `transport3d`
mode of the driver). `run_limited_blocks.sh`, results in
`results/limited-blocks/`.

### 7c.1 2D transport (`results/limited-blocks/{rotation,deform}-*.txt`)

100 x 100 cells, SSP-RK3 at CFL 0.4, one period, density (ratio: `/pos/mr`,
the carried ratio of section 7.1):

| scheme | rot L1 | rot min | rot max | def L1 | def l_o | rot ratio L1 | def ratio L1 |
|---|---|---|---|---|---|---|---|
| upwind | 1.078 | 8e-4 | 0.545 | 0.877 | 3e-16 | | |
| TVD MC pencils | 0.281 | 0 | 0.987 | 0.290 | 3e-15 | 0.286 | 0.304 |
| TVD superbee pencils | 0.145 | 0 | 1.000 | 0.200 | 4e-11 | | |
| MP5 pencils | 0.116 | -5.6e-3 | 1.069 | 0.150 | 1.3e-6 | | |
| Barth-Jespersen block | 0.309 | 2e-16 | 0.949 | 0.322 | 1.9e-15 | 0.306 | 0.328 |
| Venkatakrishnan block (K = 1) | 0.388 | -2.2e-2 | 0.936 | 0.374 | 2.9e-4 | 0.372 | 0.376 |
| MLP block | 0.310 | 3e-16 | 0.943 | 0.325 | 1.7e-15 | 0.309 | 0.331 |

Venkatakrishnan with K = 5 and 20: rotation L1 0.352 and 0.348, but
undershoots of 7.9 and 9.1% and overshoots of 9 and 12%.

### 7c.2 Mapped grids (`results/limited-blocks/{jitter,wavy}-density.txt`)

The `curvilinear` swirl of section 7.3, 64 cells:

| scheme | jitter L1 | jitter max | wavy L1 | wavy max |
|---|---|---|---|---|
| upwind | 1.000 | 0.829 | 1.049 | 0.491 |
| TVD MC pencils | 0.655 | 1.119 | 0.449 | 0.854 |
| TVD superbee pencils | 0.570 | 1.209 | 0.331 | 0.935 |
| Barth-Jespersen block | 0.564 | 1.162 | 0.485 | 0.833 |
| Venkatakrishnan block | 0.598 | 1.152 | 0.549 | 0.808 |
| MLP block | 0.622 | 1.127 | 0.491 | 0.823 |
| WENO5 block /pos | 0.479 | 1.224 | 0.290 | 1.114 |

(Maxima above 1 on the jittered grid are the reference-density artefact of
section 7.4, which no reconstruction removes.)

### 7c.3 3D swirling deformation (J.5, `results/limited-blocks/deform3d-*.txt`)

32^3 cells, CFL 0.4, one period (240 steps), one core, optimized build:

| scheme | L1 | L2 | min | max | seconds |
|---|---|---|---|---|---|
| upwind | 1.403 | 0.784 | 5e-33 | 0.349 | 72 |
| TVD MC pencils | 0.620 | 0.432 | 0 | 0.962 | 77 |
| MP5 pencils | 0.338 | 0.284 | -1.3e-2 | 1.036 | 83 |
| WENO5 pencils | 0.508 | 0.363 | -1.0e-2 | 1.011 | 79 |
| WENO5-Z eps=1e-40 pencils | 0.464 | 0.337 | -2.8e-3 | 0.999 | 80 |
| Barth-Jespersen block | 0.790 | 0.508 | 2e-41 | 0.831 | 108 |
| Venkatakrishnan block | 0.891 | 0.543 | -5.7e-3 | 0.775 | 110 |
| MLP block | 0.793 | 0.509 | 5e-41 | 0.825 | 134 |
| WENO5 block | 0.713 | 0.410 | -6.7e-2 | 1.261 | 701 |
| WENO5 block /pos | 0.581 | 0.419 | -1e-19 | 1.256 | 683 |
| WENO3 block | 0.764 | 0.453 | -4.2e-2 | 1.110 | 142 |

WENO5 with directional candidates ran for more than 57 minutes without
finishing (more than 4.9 times the multi-resolution block) and was
stopped; TENO5 sector candidates were not run in 3D
(`DIRECTIONAL3D=1 run_limited_blocks.sh` runs both).

Findings:

- **The limited linear blocks are bounded without face bounds** in 2D and
  3D: no undershoot, no overshoot, no overshooting mixing (Barth-Jespersen
  and MLP keep every face value in the range of the block, and under
  SSP-RK3 at CFL 0.4 that kept the densities in [0, 1]). They are the only
  block schemes so far with that property.
- **They are more diffusive than the TVD pencils on Cartesian grids**: L1
  10% larger than MC in 2D, 27% in 3D, at 1.4-1.7 times the cost
  (probably because the least-squares gradient averages over the
  transverse layers and the vertex bounds clip more than the 1D MC
  limiter; not isolated).
- **On the jittered vertex grid Barth-Jespersen blocks beat the MC pencils**
  (L1 0.564 against 0.655) and match superbee (0.570) with a smaller
  overshoot, the robust second-order baseline on vertex grids that N.16
  asked for. On the wavy map the pencils are better.
- **MLP gives the same results as Barth-Jespersen** (within 1-10%, slightly
  worse on jitter) at a higher cost; **Venkatakrishnan is dominated**
  (more diffusive at K = 1, over- and undershoots at larger K):
  removal candidates for step 9.
- **WENO5 blocks in 3D cost 9 times the pencils** and are less accurate
  (L1 0.71 against 0.51) with a 26% overshoot; the corner overshoot of
  section 7b grows in 3D.

### 7c.4 Summary for the later steps

- Keep Barth-Jespersen blocks as the bounded block baseline (vertex grids);
  MLP and Venkatakrishnan are removal candidates.
- The block stencils do not pay off on Cartesian grids in 2D or 3D at
  these resolutions; their case rests on irregular vertex grids and on
  strong deformation with mixed derivatives (section 7.1).

## 8. Exact Jacobians and implicit time stepping (step 8a)

Step 8a differentiates the pencil reconstructions in the form
(`InteriorProduct::derivative_in_form`): the reconstruction kernels are
templated on the number type and run once more on forward-mode dual
numbers with one derivative per pencil slot, which gives the gradient
`lam_m + sum_j v_j d lam_j / d v_m` of each face density. It replaces the
frozen weights in the plan of the face, so assembly, `apply` and the
matrix-free transpose need no new kernel. Exact (`is_differentiable_in_form`):
the WENO family with every weight rule, the adaptive-order rules and TENO
with the smooth cutoff, with `EpsilonScale::Fixed` and no MP clip, on
pencils without a face bound. The rest keep the Picard Jacobian (the
dual-number pass gives the derivative of the active branch for MP5, PPM,
the TVD limiters and sharp TENO; the domain-mean epsilon would add a dense
rank-one term). Blocks, directional and sector stencils: section 8b.

Checks (`tests/test_exact_jacobians.cpp`): central differences
(Richardson-extrapolated, 1e-7) for every differentiable rule in 1D to 3D,
periodic and bounded (irregular wall cells), velocity orders 2 to 6,
smooth upwind switches, reference states; Euler's identity
`J(a) a = i_X a` for the scale-invariant rules; Taylor tests of the Lie
derivative through `check_nonlinear_contract`. The Taylor test needs
smooth weights: the absolute values in the tau of Z, Z+, TENO and the
adaptive-order rules (|beta_0 - beta_2|) are kinks that random steps of
1e-2 straddle, and the fixed tiny epsilon makes the weights stiff, so the
contract runs Jiang-Shu and mapped weights with epsilon 1e-2; the kinked
rules are checked against differences at small steps.

### 8.1 Implicit midpoint (`run_implicit.sh`, `results/implicit/`)

Benchmark J.6: the Jiang-Shu combination on 200 cells, one period with
the implicit midpoint rule, each step solved to a relative residual of
1e-10 from the previous solution by defect correction with LU on the
assembled Jacobian, at most 30 iterations per step (a step that does not
converge keeps its last iterate). "Newton+LS" halves the step until the
residual falls. Mean nonlinear iterations per step / steps not converged:

| scheme | CFL 0.5 Picard | Newton | CFL 1 Picard | Newton | CFL 4 Picard | Newton | Newton+LS | CFL 16 Picard | Newton |
|---|---|---|---|---|---|---|---|---|---|
| WENO5 preset (domain-mean eps) | 7.1 / 0 | - | 8.3 / 0 | - | 11.7 / 0 | - | - | 21.2 / 0 | - |
| MP5 | 10.5 / 110 | - | 25.4 / 164 | - | 24.5 / 39 | - | - | 30 / 13 | - |
| WENO5-JS eps 1e-6 | 11.4 / 0 | 3.0 / 0 | 13.7 / 0 | 4.0 / 0 | 28.1 / 23 | 9.9 / 0 | 9.3 / 1 | 29.1 / 9 | 10.6 / 0 |
| WENO5-M eps 1e-6 | 15.4 / 0 | 3.0 / 0 | 18.6 / 2 | 4.0 / 0 | 29.9 / 47 | 9.8 / 0 | 8.8 / 0 | 27.9 / 10 | 11.4 / 0 |
| WENO5-Z eps 1e-6 | 12.7 / 0 | 3.1 / 0 | 15.9 / 1 | 4.1 / 0 | 29.7 / 47 | 12.6 / 0 | 11.7 / 3 | 27.7 / 10 | 12.9 / 0 |
| WENO5-Z eps 1e-40 | 12.8 / 0 | 3.1 / 0 | 17.0 / 3 | 4.6 / 1 | 29.7 / 47 | 12.1 / 2 | 10.5 / 1 | 28.1 / 10 | 13.7 / 1 |
| TENO6 smooth eps 1e-6 | 28.5 / 360 | 16.5 / 171 | 28.7 / 182 | 18.5 / 93 | 30 / 50 | 28.1 / 44 | 22.9 / 28 | 30 / 13 | 28.6 / 12 |
| WENO-AO eps 1e-6 | 24.1 / 124 | 3.8 / 0 | 27.7 / 142 | 4.6 / 0 | 29.2 / 44 | 12.0 / 2 | 11.4 / 3 | 28.5 / 11 | 11.9 / 1 |
| WENO7-Z eps 1e-40 | 15.0 / 1 | 3.6 / 0 | 23.4 / 58 | 6.7 / 4 | 28.8 / 40 | 16.2 / 7 | 16.0 / 12 | 29.8 / 10 | 14.9 / 1 |

(CFL 16 is 15.4: 13 steps.) A Newton iteration costs about what a Picard
iteration costs (one assembly and one LU), so the wall time follows the
iteration counts: Newton is 2.5-4.5 times faster than Picard at CFL 0.5-1
and 2-3 times at CFL 4-16.

Findings:
- Newton with the exact Jacobian converges quadratically: 3-4 iterations
  per step at CFL up to 1 for every smooth WENO rule (the last
  iterations square the residual), against 11-28 for Picard with the same fixed epsilon.
  The solutions agree (L1 the same to 3 digits where both converge).
- At CFL 4-16 the first iterates are far from the solution (the
  discontinuities move 4-16 cells); Newton needs 10-16 iterations and
  converges almost every step; Picard stalls in most steps (23-47 of 50
  not converged at CFL 4). Backtracking on the residual helps a little at
  CFL 2-8 (WENO-Z 15.8 -> 12.1 at CFL 8) and not at all at small CFL.
- Picard converges much better with the domain-mean epsilon (WENO5 preset:
  7-21 iterations, every step converged at every CFL) than with a fixed
  tiny one: the large epsilon flattens the weights. Newton is not
  available there (dense rank-one term); the fixed-epsilon schemes with
  Newton beat the preset with Picard at CFL <= 1 (3-4 against 7-8
  iterations) and lose at CFL >= 4 (10-14 against 12-21, both fine).
- WENO-AO is the worst Picard case (124 of 400 steps not converged at
  CFL 0.5, 142 of 200 at CFL 1: the switch between the high and the low polynomial is stiff)
  and one of the best Newton cases (3.8-4.6).
- TENO6 with the smooth cutoff gains little from Newton (16-28 iterations,
  many steps not converged): the cutoff is a steep sigmoid in the smoothness
  measure, so the Jacobian changes over steps much smaller than the Newton
  corrections; backtracking halves the failures. A wider cutoff
  (`teno_steepness`) would be the thing to try for implicit TENO.
- MP5 (Picard only) fails most steps and diverges at CFL 2: the clip
  switches between branches from one iterate to the next.
- Smooth data (`sine-*`): every rule converges in 1-2 iterations with
  either Jacobian; the nonlinearity of the weights is small there.

## 8b. Exact Jacobians on block stencils (step 8b)

Step 8b extends `InteriorProduct::derivative_in_form` to the block,
directional and sector stencils. Forward mode over the cells is out of the
question there (a WENO5 block reads 125 cells in 3D, a sector list up to
810), but the nonlinear weights depend on the cells only through a few
inputs: the smoothness indicators of the candidates (`c^T H c` with the
least-squares coefficients `c = M v`), the corner slopes of Zhu and Shu's
beta_1 (differences of two cells) and, with physical indicators, the
density of the upwind cell in the epsilon floor. The weight rules
(`mr_block_weights`, `block_teno`, `dk_block_weights`, beta_1) are
templated on the number type and run on dual numbers in those inputs (at
most 10: nine sector candidates and the floor); the derivative is chained to
the cells through the gradients of the inputs (`M^T (H + H^T) c`, +-1 for a
slope) and `sum_l q_l grad W_l` is added to the frozen weights of the face
density and of its derivatives (product terms). The limited blocks
differentiate the phi of the vertex that sets it: (bound - v_C) / D for
Barth-Jespersen and MLP, Venkatakrishnan's function (dual numbers in the
distance to the bound and the increment), zero where phi is 1 or 0.

Exact (`is_differentiable_in_form`): WENO3/WENO5 with Jiang-Shu or Z
weights and TENO5 with the smooth cutoff, `EpsilonScale::Fixed`, on all
three block stencils. Active branch only: sharp TENO, the block limiters
(Venkatakrishnan's epsilon is K^3 times the domain-mean scale and is held
fixed). Checks (`tests/test_exact_jacobians_blocks.cpp`): against
Richardson-extrapolated central differences the derivative is right to
1e-10 relative in 1D to 3D, periodic and bounded, velocity order 4, smooth
switches, inflow data, physical indicators on a smooth map; the frozen
weights miss by 1e-3 to 2 on the same data, so the tests separate the two.

### 8b.1 Implicit midpoint on blocks (`run_implicit_blocks.sh`, `results/implicit/blocks-*.txt`)

Benchmark J.6 in 2D (`implicit2d`): the solid-body rotation of the cosine
bells (smooth) and of LeVeque's slotted cylinder, cone and hump on the
periodic unit square, 24^2 cells, one revolution with the implicit
midpoint rule, each step solved to 1e-10 by defect correction with LU on
the assembled Jacobian (at most 30 iterations). Mean iterations per step /
steps not converged (107 steps at CFL 1, 27 at CFL 4):

| scheme | bells CFL 1 Picard | Newton | bells CFL 4 Picard | Newton | LeVeque CFL 1 Picard | Newton | LeVeque CFL 4 Picard | Newton | Newton+LS |
|---|---|---|---|---|---|---|---|---|---|
| WENO5-Z pencils | 9.8 / 0 | 3.0 / 0 | 24.9 / 7 | 5.3 / 0 | 15.5 / 3 | 4.1 / 0 | 30 / 27 | 11.9 / 0 | 10.9 / 2 |
| WENO5-Z block | 14.5 / 0 | 3.0 / 0 | 29.4 / 24 | 5.7 / 0 | 27.2 / 47 | 4.1 / 0 | 30 / 27 | 15.5 / 4 | 10.1 / 1 |
| WENO3-JS block | 4.8 / 0 | 2.7 / 0 | 7.4 / 0 | 4.2 / 0 | 7.8 / 9 | 4.0 / 3 | 11.2 / 5 | 5.3 / 1 | 5.2 / 1 |
| TENO5 smooth block | 30 / 107 | 19.7 / 53 | 30 / 27 | 29.4 / 26 | 30 / 106 | 29.7 / 103 | 30 / 27 | 30 / 27 | 29.1 / 24 |
| WENO5-JS directional | 8.2 / 0 | 2.9 / 0 | 14.5 / 6 | 5.0 / 0 | 11.1 / 3 | 3.5 / 0 | 17.6 / 8 | 5.6 / 0 | 5.5 / 0 |
| WENO5-Z directional | 3.4 / 1 | 2.2 / 0 | 4.9 / 2 | 2.8 / 0 | 3.9 / 3 | 2.3 / 0 | 4.9 / 1 | 3.3 / 1 | 3.3 / 1 |
| WENO5-Z sector | 4.2 / 4 | 2.5 / 1 | 5.4 / 2 | 3.0 / 0 | 4.8 / 3 | 2.5 / 0 | 6.9 / 3 | 4.3 / 1 | 4.6 / 2 |
| Barth-Jespersen block | 10.4 / 0 | - | 26.1 / 5 | - | 15.3 / 0 | - | 29.4 / 21 | - | - |

A Newton iteration costs what a Picard iteration costs (one assembly and
one LU of the same pattern; 23 and 25 ms for the WENO5-Z block at CFL 1),
so the wall times follow the counts: the WENO5-Z block takes 8 s with
Newton against 36 s (bells) and 11 s against 67 s (LeVeque) with Picard.
The solutions agree to three digits where both converge.

Findings:
- On multi-resolution blocks Newton is as effective as on pencils: 3-4
  iterations per step at CFL 1 on smooth and discontinuous data, against
  14-27 for Picard, which fails 47 of 107 LeVeque steps. At CFL 4 Newton
  takes 6 (bells) and 10-16 (LeVeque) iterations; backtracking brings the
  LeVeque case from 15.5 to 10.1 and the failures from 4 to 1.
- The directional and sector stencils with Z weights are easy for Picard
  already (3.4-6.9 iterations): the central candidate's linear weight 1e5
  keeps the weights close to linear. Newton still saves a third of the
  iterations (2.2-4.3). With Jiang-Shu weights Picard needs 8-18 and Newton
  2.9-5.6.
- WENO3-JS blocks need few iterations either way; plain Newton fails 3
  LeVeque steps at CFL 1 that backtracking recovers.
- TENO5 with the smooth cutoff gains nothing on blocks either: the cutoff
  is steep in the indicators, so Newton stalls like Picard (19-30
  iterations, most steps not converged), as on pencils (section 8.1).
- Barth-Jespersen blocks (Picard only; their derivative is the active
  branch, not an exact Jacobian) converge at CFL 1 in 10-15 iterations
  and fail most LeVeque steps at CFL 4.
- The block solutions keep the accuracy findings of sections 7-7c: the
  multi-resolution blocks with fixed epsilon clip the bells (max 0.45-0.49
  against 0.78 on pencils at 24^2), the directional and sector stencils
  undershoot slightly at CFL 4 (-0.005).

## 9. Conclusions: cost, removed schemes, defaults (step 9)

Step 9 measures the cost (J.8), removes the schemes that the earlier
sections showed to be dominated (decision N.2: removed from the library,
their results kept here), and sets the defaults from the evidence
(decision N.4). The recommendations by use are in
`docs/user-guide/products.rst` ("Choosing a reconstruction").

### 9.1 Cost (J.8, `run_cost.sh`, `results/cost/cost-{2d,3d}.txt`)

Mode `cost` of the study driver: the best-of time of one application of
`L_X` to a twisted n-form (LeVeque's shapes in 2D, the sphere and bell of
section 7c.3 in 3D) on the periodic square (256^2 cells) and cube (48^3
cells), and of the assembly of the Picard (frozen) and, where there is
one, the exact Jacobian, with the flux `u_i = 1 + 0.5 sin(2 pi x_{i+1})`;
one OpenMP thread, optimized build. Times relative to one application of
the WENO5 preset (2D 43.6 ms, 3D 109 ms):

| scheme | 2D apply | Picard | exact | 3D apply | Picard | exact |
|---|---|---|---|---|---|---|
| upwind | 0.94 | 2.27 | 2.37 | 0.86 | 2.00 | 2.12 |
| centered (order 2 / 4 / 6) | 0.86-0.90 | 2.48-3.38 | 2.39-3.47 | 0.87-0.92 | 2.30-3.43 | 2.33-3.29 |
| WENO3, WENO3-Z | 0.90-0.97 | 2.62-2.77 | - | 0.99-1.07 | 2.73-2.82 | - |
| WENO5 (preset) | 1.00 | 3.23 | - | 1.00 | 3.26 | - |
| WENO5-Z, fixed eps | 1.21 | 3.73 | 4.91 | 1.17 | 3.86 | 4.65 |
| WENO7-Z, fixed eps | 1.25 | 4.30 | 5.73 | 1.27 | 4.35 | 6.04 |
| WENO-CU6, fixed eps | 1.25 | 3.82 | 5.64 | 1.11 | 3.91 | 5.50 |
| TENO5 / TENO6 / TENO8 | 1.15 / 1.16 / 1.47 | 3.58 / 3.96 / 4.82 | - | 1.11 / 1.15 / 1.48 | 3.48 / 3.82 / 5.05 | - |
| WENO-AO / CWENO-Z | 1.07 / 1.16 | 3.63 / 3.66 | 5.59 / 5.76 | 1.10 / 1.03 | 3.51 / 3.43 | 5.63 / 5.42 |
| TVD (MC, Koren, superbee) | 0.92-0.94 | 2.42-2.53 | - | 0.97-1.00 | 2.18-2.28 | - |
| MP5 / PPM | 0.93 / 1.20 | 3.27 / 2.85 | - | 0.92 / 1.14 | 3.24 / 2.61 | - |
| WENO5-Z + MP clip | 1.32 | 3.99 | - | 1.31 | 3.82 | - |
| WENO5-Z + BVD / MP5 + BVD | 2.52 / 1.50 | 5.96 / 4.32 | - | 2.26 / 1.26 | 5.97 / 3.95 | - |
| WENO5 + `FaceBound::Positive` | 0.95 | 2.66 | - | 1.00 | 2.31 | - |
| WENO5, velocity order 6 | 3.18 | 11.95 | - | 8.11 | 36.5 | - |
| WENO5-Z, velocity order 6 | 4.27 | 14.55 | 19.24 | 10.94 | 42.2 | 55.2 |
| WENO5 / WENO5-Z `Block` | 3.38 / 3.59 | 12.5 / 12.1 | - / 16.4 | 23.1 / 23.7 | 88.3 / 89.3 | - / 118 |
| Barth-Jespersen `Block` | 0.90 | 3.41 | - | 2.33 | 9.67 | - |
| WENO5 / WENO5-Z `Directional` | 14.5 / 13.9 | 44.7 / 44.9 | - / 50.8 | not run | | |
| WENO5-Z / TENO5 `Sector` | 14.8 / 15.0 | 51.1 / 51.2 | 57.4 / - | not run | | |

- **The reconstruction is a small part of one application.** Upwind costs
  0.86-0.94 of WENO5 and TENO8, the most expensive pencil rule, 1.47: most
  of the time is scheme independent (velocity averaging, the face loops
  and the exterior derivative). Choosing among the pencil rules is a
  question of accuracy, not of cost (open performance item in `TODO.md`).
- An assembled Jacobian costs 2-4 applications (Picard) and 2.4-6.3 (exact);
  the exact one costs 1.3-1.6 times the frozen one, far less than the
  Picard iterations it saves (section 8).
- What does cost: velocity order 6 (3-4 times in 2D, 8-11 times in 3D),
  THINC-BVD on WENO5-Z (2.3-2.5 times), the multi-resolution blocks (3.4
  times in 2D, 23 in 3D) and the directional and sector candidates (14-15
  times in 2D; not run in 3D). The limited linear blocks cost the
  pencils' price in 2D and 2.3 times in 3D.

### 9.2 Removed schemes

Chris chose to remove six schemes (2026-12-12). Each was dominated on
every benchmark by a scheme that stays; the measurements stay in the
sections cited, and the study scripts no longer request them.

**1. Mapped weights (`WenoWeights::Mapped`, Henrick, Aslam and Powers
2005).** Kept: Z (Borges et al. 2008).
- Order 5, same order and error at critical points as Z (4.8e-10, rate
  5.00, section 2.1), but a narrower resolved band (Re within 0.01 up to
  kh 0.98 against 1.08, section 2.2).
- Jiang-Shu combination (section 2.3), L1 / overshoot: 1 period 2.67e-2 /
  5.3 % (Z 2.62e-2 / 4.4 %), 10 periods 4.78e-2 / 4.6 % (Z 4.77e-2 /
  4.3 %): more overshoot for the same error. With the fixed epsilon Z
  reaches 4.40e-2 / 1.6 % and keeps its order at critical points (mapped
  weights were not run with the fixed epsilon; Z is the rule the study
  carried forward).
- Order 3: equal to Z (5.36e-2 against 5.40e-2, 1.06e-1 both), so no
  reason to keep a second rule. Order 7: the same errors at critical
  points as Z, narrower band (1.08 against 1.28, section 4.2).
- Implicit stepping (section 8.1, eps 1e-6): Picard needs 15.4-18.6
  iterations per step at CFL 0.5-1 against 12.7-15.9 for Z; Newton the
  same.
- Cost: the same as Z (2D apply 1.23 against 1.21, section 9.1).
- Not available on block stencils (TypeError since step 7b).

**2. WENO-ZQ and MR-WENO on pencils (`AdaptiveOrderScheme::WenoZQ`,
`MultiResolution`; Zhu and Qiu 2016/2018).** Kept: WENO-AO, CWENO-Z and
WENO5-Z. (The multi-resolution weights of `ExtrusionStencil::Block` are a
different rule, Zhu and Shu's on the block candidates, and stay.)
- Their global indicator `tau` is a squared difference of indicators
  compared with `beta` at a different power, so the weights are **not
  scale invariant**: scaling the data changes the scheme (section 4.3).
- Jiang-Shu combination (section 4.3), L1 / overshoot, 10 periods: with
  the fixed epsilon WENO-ZQ 4.53e-2 / 4.7 %, MR-WENO 4.67e-2 / 4.5 %,
  against WENO5-Z 4.40e-2 / 1.6 % and CWENO-Z 4.65e-2 / none; with the
  domain-mean epsilon 4.76e-2 / 5.1-5.2 %. They overshoot with either
  epsilon.
- Order: 5 at critical points, but erratic below 80 cells with the fixed
  epsilon (rates 5.7-8.1, section 4.1) and wandering in the 3D Lie
  derivative (3.6-5.8, where WENO-AO and CWENO-Z give 4.7-5.1, section
  4.4).
- Most grid-scale dissipation of the order-5 schemes (-Im at kh = pi 1.48
  and 1.37 against 1.07 for WENO5-Z, section 4.2).
- Cost: the same as the other adaptive-order rules (section 9.1).

**3. TENO7 (`Reconstruction::TENO` at order 7).** Kept: TENO6 and TENO8.
- Jiang-Shu combination (section 4.3), L1 / overshoot: 1 period 1.68e-2
  / 0.14 % (TENO6 1.87e-2 / 1.5 %, TENO8 1.55e-2 / 1.1 %), 10 periods
  3.25e-2 / 1.4 % with a **3.1 % undershoot** (TENO6 3.03e-2 / 0.08 %,
  TENO8 2.77e-2 / 0.6 %): less accurate than TENO6 after ten periods and
  not bounded.
- Resolved band (section 4.2): no dissipation up to kh 1.18, against 1.77
  for TENO6 and 1.67 for TENO8 (its linear scheme is upwind-biased; the
  even orders are central).
- Same order as WENO7-Z, which has no overshoot or undershoot at all
  (3.09e-2 / none) and an exact Jacobian.
- Cost: 1.34 (2D apply) against 1.16 for TENO6; refused by THINC-BVD.

**4. Minmod and van Leer limiters (`SlopeLimiter::Minmod`, `VanLeer`).**
Kept: monotonized central (the default), Koren and superbee.
- Jiang-Shu combination (section 5.3), L1 after 1 / 10 periods (all TVD
  limiters are bounded): minmod 1.15e-1 / 2.69e-1, van Leer 6.73e-2 /
  1.77e-1, MC 5.52e-2 / 1.48e-1, Koren 4.50e-2 / 1.04e-1, superbee
  2.70e-2 / 3.99e-2.
- 2D solid-body rotation (section 5.5), L1 / max: minmod 0.49 / 0.77, van
  Leer 0.33 / 0.93, MC 0.28 / 0.99, Koren 0.25 / 0.99, superbee 0.145 /
  1.000.
- Real mixing in the swirling deformation (section 5.5): minmod l_r
  2.6e-3, almost four times MC's 7.0e-4.
- Critical points (section 5.1): minmod 1.8e-4 (rate 2.00), van Leer
  9.7e-5 (2.26), MC and Koren 4.6e-5 (3.04).
- Dissipation (section 5.2): minmod has the narrowest band of every
  limiter (-Im below 0.01 only up to kh 0.29, MC and Koren 0.49).
- Same cost as MC (section 9.1). With MC as the robust default and
  superbee as the sharp one, neither adds a trade-off.

**5. Venkatakrishnan block limiter (`BlockLimiter::Venkatakrishnan`,
`ReconstructionOptions::venkatakrishnan_k`).** Kept: Barth-Jespersen
(the default).
- 2D, 100^2, one period (section 7c.1), L1 / min / max: rotation 0.388 /
  -2.2e-2 / 0.936 against Barth-Jespersen 0.309 / 2e-16 / 0.949; swirl
  0.374 against 0.322, with overshooting mixing l_o 2.9e-4 (BJ 1.9e-15).
  It is more diffusive **and** leaves the bounds.
- Larger K clips less but makes it worse: K = 5 and 20 give rotation L1
  0.352 and 0.348 with undershoots of 7.9 and 9.1 % and overshoots of 9
  and 12 %.
- Mapped grids (section 7c.2), L1: jitter 0.598 (BJ 0.564), wavy 0.549
  (BJ 0.485). 3D swirl (section 7c.3): L1 0.891 against 0.790, min
  -5.7e-3 (BJ bounded).
- Its epsilon is K^3 times the domain-mean scale, held fixed in the
  derivative, so the exact-Jacobian tests needed K = 1e-4 (section 8b).
- Cost: the same as Barth-Jespersen (section 9.1).

**6. MLP block limiter (`BlockLimiter::MultiDimensional`, MLP-u1).**
Kept: Barth-Jespersen.
- Same results as Barth-Jespersen within 1-10 %, never better: 2D
  rotation L1 0.310 against 0.309, swirl 0.325 against 0.322 (section
  7c.1); jitter 0.622 against 0.564, wavy 0.491 against 0.485 (section
  7c.2); 3D swirl 0.793 against 0.790 (section 7c.3). Bounded like
  Barth-Jespersen.
- Cost: 1.2 times Barth-Jespersen in 2D, 1.6 times in 3D (apply, section
  9.1; 3D swirl run 134 s against 108 s, section 7c.3).

**Kept although named as candidates earlier:**
- Z (and TENO) weights on `Directional` and `Sector` blocks: their
  accuracy equals Jiang-Shu's there (section 7b), but with Z weights
  Picard needs 3.4-6.9 iterations per step against 8-18 with Jiang-Shu,
  and Newton 2.2-4.3 (section 8b); TENO on sectors is the most accurate
  unbounded block scheme (section 7b).
- CWENO-Z: bounded in the Jiang-Shu test with the fixed epsilon (4.65e-2,
  no overshoot) but no more accurate than WENO5-Z; it stays as the
  bounded order-5 adaptive-order rule.

### 9.3 Defaults

Chris chose (2026-12-12) Z weights and the epsilon per rule:

- `ReconstructionOptions::weights` defaults to `WenoWeights::Z` (was
  Jiang-Shu): the best order-5 rule (section 2), the rule of WENO7 without
  overshoot (section 4.3), and Picard-friendly on directional and sector
  blocks (section 8b). TENO and the adaptive-order family have their own
  weights and accept the default or Jiang-Shu.
- `ReconstructionOptions::epsilon_scale` defaults to the new
  `EpsilonScale::Auto` (was the domain mean), which
  `resolved_epsilon_scale()` turns into:
  - **fixed** (1e-40) for Z at orders 5 and 7, WENO-CU6, TENO and the
    adaptive-order family on pencils, and Z and TENO on `Directional` and
    `Sector`. With it WENO5-Z keeps order 5 at critical points and
    overshoots 1.6 % instead of 4.3 % after ten periods (sections 2.1,
    2.3), WENO7-Z does not overshoot (section 4.3), TENO and WENO-CU6 stop
    overshooting by 6-12 % (section 3.3), CWENO-Z stays bounded (section
    4.3), the rules become differentiable (Newton 3-4 iterations per step
    against 11-28 for Picard, section 8.1), and the sector and directional
    Z weights converge in 3.4-6.9 Picard iterations (section 8b);
  - **domain mean** for Jiang-Shu and Z+ (Z+ drops to order 4.1 at
    critical points with the fixed epsilon, section 2.1; Jiang-Shu loses
    accuracy there, 3.2e-9 at eps 1e-6 against 1.6e-9, and as published
    drops towards order 3 for smaller eps; at order 7 both drop to 6 with
    a constant velocity, `tests/test_adaptive_order.cpp`), order 3
    (WENO3-Z drops to 2.1, section 2.1), the multi-resolution weights of `Block` (the fixed epsilon clips
    the extrema there: maximum 0.91-0.93, L1 +11-34 %, section 7b) and
    every other reconstruction. The presets `WENO3`/`WENO5` keep Jiang and
    Shu's weights and the domain mean whatever the options say, and
    `ExtrusionOptions` still defaults to `Centered`.
- **BVD guard:** `bvd` after a rule of order 5 or 6 on the domain-mean
  epsilon throws, unless the MP clip runs first (WENO5-JS + BVD overshoots
  52 % after ten periods, section 6.3). Order 3 is exempt: it takes the
  domain mean, and WENO3-Z + BVD stays in [-0.001, 1.000] in the 2D
  rotation (section 6.4).
- **Names** show the epsilon only where it differs from the automatic
  choice: `extrusion-weno5-z` is WENO5-Z with the fixed epsilon,
  `extrusion-weno5-z-dm` the same rule on the domain mean,
  `extrusion-weno5-jiang-shu-eps1e-40` Jiang-Shu on the fixed one. Names
  of earlier sections (`-eps1e-40` everywhere the fixed epsilon was set)
  are those of the runs as recorded.
- With the fixed epsilon the sensor of the adaptive TENO cutoff takes the
  papers' unscaled `xi^2`, so TENO-A is scale invariant only with the
  domain mean (it was measured with the domain mean in section 3).

## Notes on the tools

- Reconstruction specs of the study (`tests/recon_spec.hpp`) keep their
  recorded meaning after step 9: a family spec without `eps=` runs on the
  domain-mean epsilon, as before; the token `auto` asks for the library
  default (`EpsilonScale::Auto`). The removed schemes' specs are gone, so
  the scripts that ran them (`run_baseline.sh` and friends) no longer
  request them; their results stay in `results/`.
- Mode `cost <specs> [N] [dim]` (step 9, J.8) times one application of
  the Lie derivative and the assembly of its Picard and exact Jacobians;
  `run_cost.sh` runs it in 2D (256^2) and 3D (48^3).

- `declib_interior_convergence` now takes a comma-separated list of
  reconstruction specs (`tests/recon_spec.hpp`) and gives open boxes the
  halo dual-hosted forms need (it aborted on those before).
- On open boxes its reference for the Lie derivative of dual-hosted
  k-forms, k >= 1, is `d R(i_X alpha)`, which does not hold the de Rham map
  on the cut cells at the walls, so it prints `n/a` there;
  `tests/test_inflow.cpp` (`LieDerivativeOfDualHostedForms`) measures that
  case against the exact Lie derivative of a constant velocity.
