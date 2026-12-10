# Extrusion reconstructions: findings

The comparison study of `TODO-extrusion-reconstructions.md` (section J).
Each step of the plan adds its schemes here. Raw outputs are in `results/`,
produced by `run_baseline.sh` on an optimized build
(`-DCMAKE_BUILD_TYPE=Release`, one rank per run, `OMP_NUM_THREADS=1`);
`plot_baseline.py` draws the figures and `summarize_convergence.py` the rate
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

## 2. Notes on the tools

- `declib_interior_convergence` now takes a comma-separated list of
  reconstruction specs (`tests/recon_spec.hpp`) and gives open boxes the
  halo dual-hosted forms need (it aborted on those before).
- On open boxes its reference for the Lie derivative of dual-hosted
  k-forms, k >= 1, is `d R(i_X alpha)`, which does not hold the de Rham map
  on the cut cells at the walls, so it prints `n/a` there;
  `tests/test_inflow.cpp` (`LieDerivativeOfDualHostedForms`) measures that
  case against the exact Lie derivative of a constant velocity.
