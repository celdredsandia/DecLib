"""An inverse problem: recover a diffusion coefficient from a solution.

The Python version of examples/inverse_coefficient.cpp. The state u (a
primal 0-form on the unit square) solves the nonlinear Poisson problem

    -div(c grad u) + u^3 = f,   u = g on the boundary,

whose coefficient c (a 0-form too) enters through MaterialHodgeStar. From
observations d of u, the coefficient minimizes

    j(c) = (u(c) - d, u(c) - d) / 2 + beta (grad(c - 1), grad(c - 1)) / 2.

The residual R(u, c) is one expression graph. Newton's method solves
R(u, c) = 0 for u; at the solution the gradient is

    R_u^T lambda = J_u          LinearSolver.solve_transpose
    j_c = J_c - R_c^T lambda    one reverse sweep of R

with R_u the Jacobian of the same graph: the adjoint of the converged
residual, not of the solver. The script checks the gradient against a
central difference of the whole solve, then runs L-BFGS in the L2 inner
product of the coefficients (InnerProduct.riesz turns the covector j_c
into a form).
"""

import math
import sys
from collections import deque

import petsc4py

petsc4py.init(sys.argv)
from petsc4py import PETSc  # noqa: E402

import declib as dl  # noqa: E402

N = 32
BETA = 1e-7


def u_manufactured(x, y):
    return 1 + 0.5 * math.sin(math.pi * x) * math.sin(math.pi * y) + x * y


def c_true_fn(x, y):
    return 1 + 0.5 * math.exp(-((x - 0.6) ** 2 + (y - 0.4) ** 2) / 0.02)


topo = dl.StagTopology((N, N), boundary=dl.Boundary.GHOSTED)
M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo, lengths=(1.0, 1.0)))
V = M.space(0, dl.Orientation.STRAIGHT)  # the state and the coefficient
ip = dl.InnerProduct(V)
walls = [dl.BoundaryRegion.all()]

# Boundary values and source of u_manufactured for c = 1.
g = V.from_function(lambda x, y: 1 + x * y)
f = V.from_function(lambda x, y: math.pi**2 * math.sin(math.pi * x) * math.sin(math.pi * y)
                    + u_manufactured(x, y) ** 3)
c = V.zeros()
c.vec.set(1.0)
d = V.zeros()

d0 = dl.ExteriorDerivative(V)
S = dl.MaterialHodgeStar(d0.range, V)
dd = dl.ExteriorDerivative(S.range)
inv = dl.HodgeStar(dd.range)
P = dl.boundary_projection(V, walls)


def residual(u, cc):
    """P G(Pu + (I - P) g) + (I - P)(u - g): what the solvers solve for u = g on the walls."""
    gg = dl.Expr.parameter(g, "g")
    ue = dl.with_essential_values(u, gg, walls)
    r = -inv(dd(S(cc, d0(ue)))) + ue * ue * ue - dl.Expr.parameter(f, "f")
    ug = u - gg
    return P(r - ug) + ug


u_arg, c_arg = dl.Expr.argument(V, "u"), dl.Expr.argument(V, "c")
R = dl.ComposedOperator(residual(u_arg, dl.Expr.parameter(c, "c")), [u_arg], "residual")
Rall = dl.ComposedOperator(residual(u_arg, c_arg), [u_arg, c_arg], "residual")
ud, dc = u_arg - dl.Expr.parameter(d, "d"), d0(c_arg - 1.0)
J = dl.ComposedFunctional(0.5 * dl.inner(ud, ud) + (0.5 * BETA) * dl.inner(dc, dc), [u_arg, c_arg], "misfit")


def solve(u):
    """u(c) by Newton's method; False if it does not converge."""
    solver = dl.NonlinearSolver(prefix="inverse_", rtol=1e-12, atol=1e-13, linear_rtol=1e-12,
                                throw_on_divergence=False)
    solver.problem = dl.NonlinearProblem(R, V.zeros())
    g.vec.copy(u.vec)
    return solver.solve(u).converged


def gradient(u, gc):
    """j(c), and its coefficient covector at the solution u into gc."""
    Ju = V.zeros()
    j = J.covector([u, c], [Ju, gc])
    solver = dl.LinearSolver(prefix="adjoint_", rtol=1e-12, essential_conditions=False)
    solver.problem = dl.LinearProblem(Rall.jacobian([u, c], 0), Ju)
    lam, Rc = V.zeros(), V.zeros()
    solver.solve_transpose(lam, Ju)
    Rall.apply_jacobian_transpose([u, c], lam, [None, Rc])
    gc.axpy(-1.0, Rc)
    return j


def norm(a):
    return math.sqrt(ip(a, a))


# The data: the solution for the true coefficient.
c_true = V.from_function(c_true_fn)
c_true.vec.copy(c.vec)
u = V.zeros()
solve(u)
u.vec.copy(d.vec)
c.vec.set(1.0)


def c_error():
    e = c.copy()
    e.axpy(-1.0, c_true)
    return norm(e)


# The gradient against a central difference of the whole solve.
solve(u)
gc = V.zeros()
j = gradient(u, gc)
direction = V.from_function(lambda x, y: math.sin(3 * x) * math.cos(2 * y))
h = 1e-5
uh = V.zeros()
c.axpy(h, direction)
solve(uh)
jp = J(uh, c)
c.axpy(-2 * h, direction)
solve(uh)
jm = J(uh, c)
c.axpy(h, direction)
fd, adj = (jp - jm) / (2 * h), gc.vec.dot(direction.vec)
PETSc.Sys.Print(f"gradient check: adjoint {adj:.10e}, central difference {fd:.10e}, "
                f"relative error {abs(adj - fd) / abs(fd):.1e}")
j0, e0 = j, c_error()

# L-BFGS in the L2 inner product: r = M^{-1} j_c is the gradient as a form.
memory = deque(maxlen=6)  # (s, y, rho)
r = ip.riesz(gc)
PETSc.Sys.Print(f"{'it':>4} {'j':>12} {'|grad j|':>12} {'|c - c_true|':>12}")
PETSc.Sys.Print(f"{0:4d} {j:12.4e} {norm(r):12.4e} {e0:12.4e}")
iterations = 40
for it in range(1, iterations + 1):
    q = r.copy()  # two-loop recursion
    alpha = []
    for s, y, rho in reversed(memory):
        a = rho * ip(s, q)
        alpha.append(a)
        q.axpy(-a, y)
    alpha.reverse()
    if memory:
        s, y, rho = memory[-1]
        q *= 1 / (rho * ip(y, y))
    for (s, y, rho), a in zip(memory, alpha):
        q.axpy(a - rho * ip(y, q), s)
    q *= -1.0  # the search direction
    slope = gc.vec.dot(q.vec)
    if slope >= 0:
        memory.clear()
        continue
    # Backtracking (Armijo), with a first step of 1 for L-BFGS.
    c_old, r_old = c.copy(), r.copy()
    t = 1.0 if memory else 1 / norm(r)
    accepted = False
    for _ in range(30):
        c_old.vec.copy(c.vec)
        c.axpy(t, q)
        if c.vec.min()[1] > 0 and solve(u) and J(u, c) <= j + 1e-4 * t * slope:
            accepted = True
            break
        t *= 0.5
    if not accepted:
        break
    j = gradient(u, gc)
    r = ip.riesz(gc)
    s, y = c.copy(), r.copy()
    s.axpy(-1.0, c_old)
    y.axpy(-1.0, r_old)
    sy = ip(s, y)
    if sy > 0:
        memory.append((s, y, 1 / sy))
    if it % 5 == 0 or it == iterations:
        PETSc.Sys.Print(f"{it:4d} {j:12.4e} {norm(r):12.4e} {c_error():12.4e}")

e1 = c_error()
PETSc.Sys.Print(f"misfit {j0:.3e} -> {j:.3e}, coefficient error {e0:.3e} -> {e1:.3e}")
if abs(adj - fd) > 1e-5 * abs(fd) or j > 1e-2 * j0 or e1 > 0.25 * e0:
    raise SystemExit("unexpected result")
