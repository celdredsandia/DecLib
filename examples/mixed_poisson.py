"""Mixed Poisson problem on the unit square, solved as a block system.

The Python version of examples/mixed_poisson.cpp. The unknowns are a flux
sigma (a primal 1-form) and a potential u (a primal 2-form):

    [ s0        d^dagger s1 ] [sigma]   [   0   ]
    [ s1 d      0           ] [  u  ] = [ -s1 f ],

so -lap u = f with u = 0 on the boundary. The solver uses MATNEST and
PCFIELDSPLIT with a full Schur factorization preconditioned by the exact
Schur complement, so the outer Krylov method converges in one iteration.
Options on the command line (prefix mixed_) override the defaults below.
"""

import math
import sys

import petsc4py

petsc4py.init(sys.argv)
from petsc4py import PETSc  # noqa: E402

import declib as dl  # noqa: E402

defaults = {
    "mixed_ksp_type": "fgmres",
    "mixed_pc_fieldsplit_type": "schur",
    "mixed_pc_fieldsplit_schur_fact_type": "full",
    "mixed_fieldsplit_sigma_ksp_type": "preonly",
    "mixed_fieldsplit_sigma_pc_type": "jacobi",  # exact: s0 is diagonal
    "mixed_fieldsplit_u_ksp_type": "cg",  # the Schur complement is definite
    "mixed_fieldsplit_u_ksp_rtol": "1e-12",
    "mixed_fieldsplit_u_pc_type": "jacobi",
}
opts = PETSc.Options()
for key, value in defaults.items():
    if not opts.hasName(key):
        opts[key] = value


def u_exact(x, y):
    return math.sin(math.pi * x) * math.sin(math.pi * y)


def solve(N):
    topo = dl.StagTopology((N, N), boundary=dl.Boundary.GHOSTED)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo, lengths=(1.0, 1.0)))
    Vs = M.space(1, dl.Orientation.STRAIGHT)
    d = dl.ExteriorDerivative(Vs)
    s0, s1 = dl.HodgeStar(Vs), dl.HodgeStar(d.range)
    W = dl.MultiFormSpace([Vs, d.range], ["sigma", "u"])
    A = dl.MultiOperator([[s0, d.pairing_adjoint() @ s1], [s1 @ d, None]], W)

    f = d.range.from_function(lambda x, y: 2 * math.pi**2 * u_exact(x, y))
    b = A.ranges.zeros()
    b[1] = s1(f)
    b[1] *= -1.0  # d^dagger s1 u = s0 delta u, so s1 d sigma = -s1 f gives -lap u = f

    problem = dl.LinearProblem(A, b)
    problem.set_schur_preconditioner(-1.0 * (A.block(1, 0) @ dl.inverse(A.block(0, 0)) @ A.block(0, 1)))
    solver = dl.LinearSolver(prefix="mixed_", rtol=1e-8)
    solver.problem = problem
    x = W.zeros()
    result = solver.solve(x)
    e = x["u"].copy()
    e -= d.range.from_function(u_exact)
    return e.norm("max"), result.iterations


(e16, it16), (e32, it32) = solve(16), solve(32)
rate = math.log2(e16 / e32)
PETSc.Sys.Print(f"max error of u: {e16:.3e} (16x16), {e32:.3e} (32x32), rate {rate:.2f}")
PETSc.Sys.Print(f"outer iterations: {it16}, {it32}")
# u holds cell integrals: their error is h^2 times that of the cell averages (second order).
if rate < 3.8 or it16 != 1 or it32 != 1:
    raise SystemExit("unexpected convergence")
