"""Newton's method for a nonlinear Poisson problem on the unit square.

Solves -lap u + u^3 = f for a 0-form u with u = g on the boundary
(essential conditions), where f and g come from the exact solution
u = 1 + sin(pi x) sin(pi y) + x y / 2. The operator is a ComposedOperator
built from the Hodge Laplacian and the pointwise cube; its Jacobian
L + 3 u^2 is exact, so the solver runs Newton's method, and the residual
norm falls quadratically. Options with the prefix poisson_ (such as
-poisson_snes_monitor) configure the SNES.
"""

import math
import sys

import petsc4py

petsc4py.init(sys.argv)
from petsc4py import PETSc  # noqa: E402

import declib as dl  # noqa: E402


def u_exact(x, y):
    return 1 + math.sin(math.pi * x) * math.sin(math.pi * y) + 0.5 * x * y


def source(x, y):
    # -lap u + u^3
    return 2 * math.pi**2 * math.sin(math.pi * x) * math.sin(math.pi * y) + u_exact(x, y) ** 3


def solve(N):
    topo = dl.StagTopology((N, N), boundary=dl.Boundary.GHOSTED)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo, lengths=(1.0, 1.0)))
    V = M.space(0, dl.Orientation.STRAIGHT).with_essential([dl.EssentialCondition(dl.BoundaryRegion.all(), u_exact)])
    u = dl.Expr.argument(V, "u")
    F = dl.ComposedOperator(dl.hodge_laplacian(V)(u) + u * u * u, [u], "nonlinear Poisson")

    problem = dl.NonlinearProblem(F, V.from_function(source))
    solver = dl.NonlinearSolver(prefix="poisson_", rtol=1e-12, atol=1e-12, linear_rtol=1e-12)
    solver.problem = problem
    solver.snes.setConvergenceHistory()
    x = V.zeros()
    result = solver.solve(x)
    history = solver.snes.getConvergenceHistory()[0]
    x -= V.from_function(u_exact)
    return x.norm("max"), result, history


(e16, r16, _), (e32, r32, h32) = solve(16), solve(32)
rate = math.log2(e16 / e32)
PETSc.Sys.Print(f"Newton iterations: {r16.iterations} (16x16), {r32.iterations} (32x32)")
PETSc.Sys.Print("residual norms (32x32): " + ", ".join(f"{h:.1e}" for h in h32))
PETSc.Sys.Print(f"max error: {e16:.3e} (16x16), {e32:.3e} (32x32), rate {rate:.2f}")
if rate < 1.8 or r32.iterations > 8:
    raise SystemExit("unexpected convergence")
