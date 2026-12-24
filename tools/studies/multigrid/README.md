# Geometric multigrid: offline study

The study behind `plans/TODO-geometric-multigrid.md` (section C). It is
NumPy and SciPy only, not library code: a 2D cubical complex with diagonal
Hodge stars, periodic or with walls (uniform primal cells, half dual
cells), on one process. Its numbers are those of the study's operators.

| File | What it does |
|---|---|
| `dec2d.py` | The complex (`d`, diagonal stars), the one-dimensional transfer tables and their tensor products on the primal and the dual complex, patch builders (vertex stars, cell patches), the smoothers (Jacobi, Chebyshev, Hiptmair, additive and coloured multiplicative patches), the V-cycle, convergence factors and Krylov counts. |
| `identities.py` | The identities of the transfers: commutation with `d` on both complexes, `R P = 1`, what is kept, the Galerkin star identity, interpolation orders. |
| `study_linear.py` | Experiments E1 to E7 and E5b: scalar problems on vertices and cells, anisotropy, curl-curl with a mass term, the Hodge Laplacian of 1-forms (eliminated and mixed), the saddle point system of an implicit wave step, high-order stars. |
| `run_e5_128.py` | E5 on 128 cells with the multiplicative patches only. |
| `study_fas.py` | One implicit midpoint step of the nonlinear shallow water equations: the nonlinear cycle (FAS) against Newton with linear multigrid. |
| `results/` | The output: `identities.txt`, `linear.txt`, `nonlinear.txt`. |

To run (Python 3 with `numpy` and `scipy`; a few minutes in all):

```sh
python identities.py
python study_linear.py e1 e2 e7 e4 e3 e5 e5b e6
python run_e5_128.py
python study_fas.py
```

`study_fas.py` is the slow one: its runs at a wave Courant number of 64
with amplitude 0.5, and of 16 with amplitude 0.9, are the failing cases
and take most of the time.

Not covered: 3D, non-orthogonal maps, the wall closures of high-order
stars, walls for the saddle point and mixed problems, the dual-uniform and
shifted layouts, upwind transport, several stages, several ranks, devices.
The plan measures these with the library, step by step.
