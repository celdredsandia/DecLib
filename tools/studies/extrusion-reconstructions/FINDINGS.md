# Extrusion reconstructions: findings

The comparison study of `TODO-extrusion-reconstructions.md` (section J).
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

## Notes on the tools

- `declib_interior_convergence` now takes a comma-separated list of
  reconstruction specs (`tests/recon_spec.hpp`) and gives open boxes the
  halo dual-hosted forms need (it aborted on those before).
- On open boxes its reference for the Lie derivative of dual-hosted
  k-forms, k >= 1, is `d R(i_X alpha)`, which does not hold the de Rham map
  on the cut cells at the walls, so it prints `n/a` there;
  `tests/test_inflow.cpp` (`LieDerivativeOfDualHostedForms`) measures that
  case against the exact Lie derivative of a constant velocity.
