"""Explicit advection of a density with WENO5 and SSP-RK3.

The density rho is a twisted 2-form (its values are the masses of the
cells), advected by the divergence-free flux X = d psi of a streamfunction:

    rho_t + L_X rho = 0,    L_X rho = d i_X rho.

The interior product uses the fifth-order WENO reconstruction, so L_X is
nonlinear in rho. Because L_X rho = d (...), the total mass, the sum of the
values of rho, is conserved to round-off by every Runge-Kutta stage.

Each stage writes its update into the right-hand side of a LinearProblem
and solves it. Here the problem is the identity (x = b), which the solver
handles without a KSP; a method with a mass matrix would use
LinearProblem(mass, b) with the same loop.
"""

import math

from petsc4py import PETSc

import declib as dl

N = 64
scheme = dl.ExtrusionScheme(dl.Reconstruction.WENO5)
topo = dl.StagTopology((N, N), stencil_width=scheme.stencil_width)
M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo, lengths=(1.0, 1.0)))

# Divergence-free flux from a streamfunction (a twisted 0-form).
P = M.space(0, dl.Orientation.TWISTED)
psi = P.from_function(lambda x, y: math.sin(2 * math.pi * x) * math.sin(2 * math.pi * y) / (2 * math.pi))
X = dl.ExteriorDerivative(P)(psi)

V = M.space(2, dl.Orientation.TWISTED)
L = dl.LieDerivative(X, V, scheme)
rho = V.from_function(lambda x, y: 1.0 + math.exp(-((x - 0.3) ** 2 + (y - 0.5) ** 2) / 0.01))

problem = dl.LinearProblem.identity(V)
solver = dl.LinearSolver()
solver.problem = problem
b = problem.rhs


def stage(a, q, c, dt):
    """Solve for the stage value a * rho + c * (q - dt L_X q)."""
    b.fill(0.0).axpy(c, q).axpy(-c * dt, L(q)).axpy(a, rho)
    out = V.zeros()
    result = solver.solve(out)
    assert not result.used_ksp
    return out


def mass(q):
    return q.vec.sum()


m0 = mass(rho)
dt = 0.4 / N  # CFL 0.4 for |u| <= 1
steps = 100
for _ in range(steps):
    q1 = stage(0.0, rho, 1.0, dt)
    q2 = stage(0.75, q1, 0.25, dt)
    rho = stage(1.0 / 3.0, q2, 2.0 / 3.0, dt)

drift = abs(mass(rho) - m0) / m0
PETSc.Sys.Print(f"after {steps} steps: mass {mass(rho):.15f}, relative change {drift:.2e}")
PETSc.Sys.Print(f"density range [{rho.vec.min()[1] * N * N:.4f}, {rho.vec.max()[1] * N * N:.4f}]")
if drift > 1e-12:
    raise SystemExit("mass not conserved")
