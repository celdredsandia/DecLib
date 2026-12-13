"""Mixed Poisson problem with the cross-paired MGD Hodge star, in block form.

The Python version of examples/mgd_cross_paired_poisson.cpp. The grid is
the image of the unit square under a smooth non-orthogonal map that keeps its
boundary, and the stars are the order-4 cross-paired Galerkin stars
(GalerkinVariant.CROSS_PAIRED) with the metric on the primal side:
star = P^{-T} D M, a solve in each direction. Multiplying the mixed system

    [ s0        d^dagger s1 ] [sigma]   [   0   ]
    [ s1 d      0           ] [  u  ] = [ -s1 f ]

(-lap u = f with u = 0 on the boundary; d^dagger s1 u = s0 delta u) by P^T row by row makes every block sparse (P^T star = D M = star.mass(),
and P_1^T d~ = d^T P_2^T up to sign):

    [ D M_1     d^dagger D M_2 ] [sigma]   [    0      ]
    [ D M_2 d   0              ] [  u  ] = [ -D M_2 f  ],

the finite element system of the MGD complex (u, of degree 2 per axis, at
order 3: 2.75 over 16 to 32 cells). The cross-paired star then moves u to
the dual complex as cell integrals: star u gives the values at the cell
centres to order 4 (4.1), where the Mass star gives basis-weighted integrals
(first order in max norm, from the rows next to the walls).
The solver uses MATNEST and PCFIELDSPLIT with a full Schur factorization: LU
for D M_1 and, for the Schur complement, GMRES preconditioned by LU of PETSc's
"selfp" approximation (D M_1 lumped), about 20 iterations. LU is serial; on
several ranks choose other preconditioners. Options on the command line
(prefix cpmixed_) override the defaults below.
"""

import math
import sys

import numpy as np
import petsc4py

petsc4py.init(sys.argv)
from petsc4py import PETSc  # noqa: E402

import declib as dl  # noqa: E402

defaults = {
    "cpmixed_ksp_type": "fgmres",
    "cpmixed_pc_type": "fieldsplit",
    "cpmixed_pc_fieldsplit_type": "schur",
    "cpmixed_pc_fieldsplit_schur_fact_type": "full",
    "cpmixed_pc_fieldsplit_schur_precondition": "selfp",  # lumped D M_1 in the Schur approximation
    "cpmixed_fieldsplit_sigma_ksp_type": "preonly",
    "cpmixed_fieldsplit_sigma_pc_type": "lu",
    "cpmixed_fieldsplit_u_ksp_type": "gmres",
    "cpmixed_fieldsplit_u_ksp_rtol": "1e-12",
    "cpmixed_fieldsplit_u_pc_type": "lu",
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
    cross = dl.HodgeOptions.mgd(4, dl.GalerkinVariant.CROSS_PAIRED)
    Vs = M.space(1, dl.Orientation.STRAIGHT)
    d = dl.ExteriorDerivative(Vs)
    s0, s1 = dl.HodgeStar(Vs, cross), dl.HodgeStar(d.range, cross)
    M1, M2 = s0.mass(), s1.mass()  # P^T s0 and P^T s1, sparse
    W = dl.MultiFormSpace([Vs, d.range], ["sigma", "u"])
    A = dl.MultiOperator([[M1, d.pairing_adjoint() @ M2], [M2 @ d, None]], W)

    f = d.range.from_function(lambda x, y: 2 * math.pi**2 * u_exact(x, y))
    b = A.ranges.zeros()
    rhs = M2(f)
    rhs *= -1.0
    b[1] = rhs

    solver = dl.LinearSolver(prefix="cpmixed_", rtol=1e-10)
    solver.problem = dl.LinearProblem(A, b)
    x = W.zeros()
    result = solver.solve(x)
    u = x["u"]
    ue = d.range.from_function(u_exact)
    e = u.copy()
    e -= ue
    # u on the dual complex (values at the cell centres), cross-paired and Mass star.
    centres = s1.range.from_function(u_exact)
    uc, um = s1(u), M2(u)
    uc -= centres
    um -= centres
    c = centres.norm("max")
    return e.norm("max") / ue.norm("max"), uc.norm("max") / c, um.norm("max") / c, result.iterations


r16, r32 = solve(16), solve(32)
rate, cross_rate, mass_rate = (math.log2(r16[i] / r32[i]) for i in range(3))
PETSc.Sys.Print(f"relative max error of u: {r16[0]:.3e} (16x16), {r32[0]:.3e} (32x32), rate {rate:.2f}")
PETSc.Sys.Print(f"u at the cell centres, cross-paired star: {r16[1]:.3e}, {r32[1]:.3e}, rate {cross_rate:.2f}")
PETSc.Sys.Print(f"u at the cell centres, Mass star:         {r16[2]:.3e}, {r32[2]:.3e}, rate {mass_rate:.2f}")
PETSc.Sys.Print(f"outer iterations: {r16[3]}, {r32[3]}")
if rate < 2.5 or cross_rate < 3.5 or r16[3] > 3 or r32[3] > 3:
    raise SystemExit("unexpected convergence")
