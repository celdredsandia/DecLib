# Hollingsworth instability of the TRiSK kinetic energies

`stability.py` linearizes the f-plane shallow water equations about a
uniform flow `U` (angle 0, 0.3 or π/4 to the grid) and a uniform depth `H`
on a periodic N × N grid. Central differences give the Jacobian exactly,
because the tendencies are linear in h and quadratic in u. The script
reports the largest growth rate `max Re(λ) Δx / U`. The parameters are the
gravity wave speed `c = sqrt(g H)` and the Coriolis parameter `f`, in units
of `U / Δx`.

```
OMP_NUM_THREADS=1 PYTHONPATH=python:$PETSC_PREFIX/lib python tools/studies/trisk-hollingsworth/stability.py 8
```

Output: `results/stability-8.txt`.

There are two forms of the momentum equation:

- **height** is the non depth-weighted (height-coordinate) form of
  Hollingsworth et al. (1983) and Bell, Peixoto and Thuburn (2017):
  `u_t = -Q(q) F(H, u) - d0 B`, with `q = (d u + f) / (R H)`.
- **shallow-water** is the energy-conserving form:
  `q = (d u + f) / (R h)` and `u_t = -Q(q) F(h, u) - d0 B`.

Both forms use `h_t = -d~ F(h, u)` and `B = (K(u) + g h) / |c|`, and `F` is
the mass flux of the kinetic energy in use.

## Results (N = 8, both grid mappings give the same numbers)

Height form, energy-conserving Q (the TriskQ default):

| c/U | fΔx/U | Combinatorial | Blended 0.75 | Blended 0.625 | HKRB (β = 1/3) | Hollingsworth (β = 1/4) |
|---|---|---|---|---|---|---|
| 0.1 | 0.1 | 8.6e-2 | 5.8e-2 | 2.4e-2 | 3.4e-2 | 4e-14 |
| 0.1 | 0.5 | 2.2e-1 | 1.3e-1 | 6.9e-2 | 9.3e-2 | 1e-13 |
| 0.3 | 0.5 | 1.5e-1 | 6.5e-2 | 3.2e-2 | 4.3e-2 | 3e-14 |
| 1.0 | 0.5 | 4.3e-2 | 2.1e-2 | 1.1e-2 | 1.4e-2 | 2e-14 |

The flow angles 0.3 and π/4 give the same picture. The largest rate with
β = 1/4 over the whole table is 2e-13.

- **Without rotation (f = 0)** every energy is neutral to round-off.
- **β = 1/4 is the matched weight.** For a v-edge, the energy-conserving
  coefficients `(q_e + q_e')/2` of TriskQ average q across the flow with
  weights 1/8, 3/4, 1/8, whose symbol is `3/4 + 1/4 cos kΔ`. The vorticity
  term `-U ∂_y u'` is smoothed by that symbol, and `∂_y K'` is not. The
  energy `(1 - β) K(u) + β K(ū)` linearizes to `U·((1 - β) + β Ā) u'`, so
  β = 1/4 applies the same smoothing to `K'` and the two terms cancel.
- **HKRB's 1/3 is not matched to this Q.** It matches the averaging of the
  energy-enstrophy (EEN) scheme that Bell et al. analysed, so with this Q
  it only slows the growth, by a factor of about 2.4.
- **Scanning the weight** (`K = (1 - β) K + β K(ū)`, energy-conserving Q,
  c/U = 0.1, fΔx/U = 0.5): β = 0, 0.1, 0.2, 0.24, 0.25, 0.26, 1/3, 0.5
  give 0.22, 0.15, 0.057, 0.012, 1e-13, 0.012, 0.093, 0.23.
- **The modified mass flux is part of the cure.** If only K is modified
  and the vorticity term uses the plain combinatorial flux, as in NEMO,
  β = 1/4 grows at 7e-3 to 2e-2.
- **The accurate Q.** With `QScheme::Accurate` (`q_e W`) the combinatorial
  energy is neutral to round-off, and every modified energy is unstable:
  1/4 and 1/3 grow like the blended energies.
- **Shallow-water form.** Every energy is stable. Rates up to 3e-4 are
  finite-difference noise, from the 1/h in q.

## Not measured

- Stretched or mapped grids, and grids with walls.
- The potential-enstrophy and doubly conserving Q, which do not exist yet.
