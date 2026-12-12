"""Mixed Poisson problem on a curvilinear grid, solved as a sparse block system.

The Python version of examples/curvilinear_mixed_poisson.cpp. The grid is
the image of the unit square under a smooth non-orthogonal map that keeps its
boundary, and the Hodge stars are metric-averaged: sparse on primal 1-forms,
diagonal on 2-forms. The unknowns are a flux sigma (a primal 1-form) and a
potential u (a primal 2-form):

    [ s0        d^dagger s1 ] [sigma]   [   0   ]
    [ s1 d      0           ] [  u  ] = [ -s1 f ],

so -lap u = f with u = 0 on the boundary, and every block is sparse. The
solver uses MATNEST and PCFIELDSPLIT with a full Schur factorization; PETSc's
"selfp" Schur preconditioner replaces s0 by its diagonal (the lumped star).
Options on the command line (prefix cmixed_) override the defaults below.
"""

import math
import sys

import numpy as np
import petsc4py

petsc4py.init(sys.argv)
from petsc4py import PETSc  # noqa: E402

import declib as dl  # noqa: E402

defaults = {
    "cmixed_ksp_type": "fgmres",
    "cmixed_pc_type": "fieldsplit",
    "cmixed_pc_fieldsplit_type": "schur",
    "cmixed_pc_fieldsplit_schur_fact_type": "full",
    "cmixed_pc_fieldsplit_schur_precondition": "selfp",  # lumped s0 in the Schur approximation
    "cmixed_fieldsplit_sigma_ksp_type": "gmres",  # s0 = D M: signs times an SPD mass
    "cmixed_fieldsplit_sigma_ksp_rtol": "1e-10",
    "cmixed_fieldsplit_sigma_pc_type": "jacobi",
    "cmixed_fieldsplit_u_ksp_type": "gmres",
    "cmixed_fieldsplit_u_ksp_rtol": "1e-10",
    "cmixed_fieldsplit_u_pc_type": "gamg",
}
opts = PETSc.Options()
for key, value in defaults.items():
    if not opts.hasName(key):
        opts[key] = value


def u_exact(x, y):
    return math.sin(math.pi * x) * math.sin(math.pi * y)


def wavy(xi):
    """x = xi + 0.05 sin(2 pi xi) sin(2 pi eta) (1, 1): the unit square with curved grid lines."""
    s = 0.05 * np.sin(2 * np.pi * xi[:, 0]) * np.sin(2 * np.pi * xi[:, 1])
    return xi + s[:, None]


def solve(N):
    topo = dl.StagTopology((N, N), boundary=dl.Boundary.GHOSTED)
    M = dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, wavy))
    scheme = dl.HodgeOptions.metric_averaged()
    Vs = M.space(1, dl.Orientation.STRAIGHT)
    d = dl.ExteriorDerivative(Vs)
    s0, s1 = dl.HodgeStar(Vs, scheme), dl.HodgeStar(d.range, scheme)
    W = dl.MultiFormSpace([Vs, d.range], ["sigma", "u"])
    A = dl.MultiOperator([[s0, d.pairing_adjoint() @ s1], [s1 @ d, None]], W)

    f = d.range.from_function(lambda x, y: 2 * math.pi**2 * u_exact(x, y))
    b = A.ranges.zeros()
    b[1] = s1(f)
    b[1] *= -1.0  # d^dagger s1 u = s0 delta u, so s1 d sigma = -s1 f gives -lap u = f

    solver = dl.LinearSolver(prefix="cmixed_", rtol=1e-8)
    solver.problem = dl.LinearProblem(A, b)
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
if rate < 3.8 or it16 > 3 or it32 > 3:
    raise SystemExit("unexpected convergence")
