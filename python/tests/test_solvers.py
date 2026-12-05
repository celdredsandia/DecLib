"""Linear problems and solvers from Python (serial)."""

import math

import numpy as np
import pytest
from petsc4py import PETSc

import declib as dl

from test_contract import MAPPINGS, manifold, random_form


def primal_of(mapping):
    return dl.Orientation.STRAIGHT if mapping == dl.GridMapping.straight_on_primal() else dl.Orientation.TWISTED


def diff(a, b):
    d = a.copy()
    d -= b
    return d.norm("max")


def test_poisson_with_essential_conditions_is_second_order():
    def u(x, y):
        return math.sin(math.pi * x + 0.5) * math.sin(math.pi * y + 0.5)

    def error(N):
        M = manifold(2, N, boundary=dl.Boundary.GHOSTED)
        V = M.space(0, dl.Orientation.STRAIGHT).with_essential([dl.EssentialCondition(dl.BoundaryRegion.all(), u)])
        problem = dl.LinearProblem(dl.hodge_laplacian(V), V.from_function(lambda x, y: 2 * math.pi**2 * u(x, y)))
        solver = dl.LinearSolver(rtol=1e-12)
        solver.problem = problem
        x = V.zeros()
        result = solver.solve(x)
        assert result.converged and result.used_ksp and result.iterations > 0
        exact = V.from_function(u)
        # The prescribed values hold exactly.
        assert diff(x.boundary_values(), exact.boundary_values()) == 0
        return diff(x, exact)

    assert math.log2(error(16) / error(32)) > 1.8


def test_periodic_poisson_with_a_null_space():
    M = manifold(2, 16)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    L = dl.hodge_laplacian(V0)
    u = V0.from_function(lambda x, y: math.sin(2 * math.pi * x) * math.sin(2 * math.pi * y))
    b = L(u)
    problem = dl.LinearProblem(L, b)
    one = dl.pointwise.constant(V0, 1.0)
    s0 = dl.HodgeStar(V0)
    t = V0.zeros()
    t.vec.setArray(s0(one).vec.getArray(readonly=True))
    problem.set_null_space(dl.NullSpace.constants(V0), dl.NullSpace.from_forms([t]))
    assert len(dl.NullSpace.constants(V0)) == 1
    # An inconsistent right-hand side still converges: the transpose kernel is removed.
    problem.rhs.vec.shift(1.0)
    solver = dl.LinearSolver(rtol=1e-10)
    solver.problem = problem
    assert isinstance(solver.ksp, PETSc.KSP)
    x = V0.zeros()
    result = solver.solve(x)
    assert result.converged
    # The solution is u up to a constant; the null space removed the mean.
    x.vec.shift(-x.vec.sum() / V0.global_size)
    assert diff(x, u) < 1e-7


def test_null_space_errors():
    M = manifold(2, 4)
    with pytest.raises(TypeError):
        dl.NullSpace.constants(M.space(1, dl.Orientation.STRAIGHT))
    with pytest.raises(TypeError):
        dl.NullSpace.from_forms([])
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    f = random_form(V0)
    with pytest.raises(TypeError):
        dl.NullSpace.from_forms([f, f])
    W = dl.MultiFormSpace([V0, M.space(2, dl.Orientation.STRAIGHT)], ["p", "q"])
    N = dl.NullSpace.constants(W, "q")
    (v,) = N.vectors
    assert v["p"].norm("max") == 0 and v.norm() == pytest.approx(1.0)


def test_identity_and_diagonal_problems_need_no_ksp():
    M = manifold(2, 4)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    b = random_form(V0, 1)
    problem = dl.LinearProblem.identity(V0)
    assert problem.is_identity_problem
    problem.rhs.vec.setArray(b.vec.getArray(readonly=True))
    solver = dl.LinearSolver()
    solver.problem = problem
    x = V0.zeros()
    r = solver.solve(x)
    assert not r.used_ksp and solver.ksp is None and diff(x, b) == 0

    s0 = dl.HodgeStar(V0)
    solver = dl.LinearSolver()
    solver.problem = dl.LinearProblem(s0, s0(b))
    y = V0.zeros()
    assert not solver.solve(y).used_ksp
    assert diff(y, b) < 1e-13

    # Forcing a KSP gives the same answer.
    solver = dl.LinearSolver(strategy=dl.SolverStrategy.KRYLOV)
    solver.problem = dl.LinearProblem(s0, s0(b))
    z = V0.zeros()
    assert solver.solve(z).used_ksp and diff(z, b) < 1e-9

    W = dl.MultiFormSpace([V0, s0.range])
    xm, bm = W.zeros(), W.zeros()
    bm.vec.setArray(np.arange(W.local_size, dtype=float))
    solver = dl.LinearSolver()
    solver.problem = dl.LinearProblem.identity(W)
    assert not solver.solve(xm, bm).used_ksp
    assert diff(xm, bm) == 0


@pytest.mark.parametrize("mapping", MAPPINGS)
def test_mixed_poisson_with_an_exact_schur_complement(mapping):
    M = manifold(2, 8, boundary=dl.Boundary.GHOSTED, mapping=mapping)
    Vs = M.space(1, primal_of(mapping))
    d = dl.ExteriorDerivative(Vs)
    s0, s1 = dl.HodgeStar(Vs), dl.HodgeStar(d.range)
    W = dl.MultiFormSpace([Vs, d.range], ["sigma", "u"])
    A = dl.MultiOperator([[s0, d.pairing_adjoint() @ s1], [s1 @ d, None]], W)
    S = -1.0 * (A.block(1, 0) @ dl.inverse(A.block(0, 0)) @ A.block(0, 1))
    b = A.range.zeros()
    b[1] = random_form(A.range[1], 3)
    problem = dl.LinearProblem(A, b)
    problem.set_schur_preconditioner(S)
    opts = PETSc.Options()
    settings = {
        "pymixed_pc_fieldsplit_type": "schur",
        "pymixed_pc_fieldsplit_schur_fact_type": "full",
        "pymixed_fieldsplit_sigma_ksp_type": "preonly",
        "pymixed_fieldsplit_sigma_pc_type": "jacobi",
        "pymixed_fieldsplit_u_ksp_type": "gmres",
        "pymixed_fieldsplit_u_ksp_rtol": "1e-11",
        "pymixed_fieldsplit_u_ksp_gmres_restart": "300",
        "pymixed_fieldsplit_u_pc_type": "jacobi",
        "pymixed_ksp_type": "fgmres",
    }
    for k, v in settings.items():
        opts[k] = v
    try:
        solver = dl.LinearSolver(prefix="pymixed_", rtol=1e-8)
        solver.problem = problem
        assert solver.ksp.getPC().getType() == "fieldsplit"
        x = W.zeros()
        r = solver.solve(x)
    finally:
        for k in settings:
            opts.delValue(k)
    assert r.iterations == 1
    res = A(x)
    res -= b
    assert res.norm("max") < 1e-8 * max(1.0, b.norm("max"))


def test_python_operator_matrix_free():
    class Shifted(dl.LinearOperator):
        """L + I, implemented in Python."""

        def __init__(self, L):
            self.L = L
            self.domain = self.range = L.domain

        def apply(self, x, y):
            self.L.apply(x, y)
            y += x

        def apply_transpose(self, y, x):
            self.L.apply_transpose(y, x)
            x += y

    M = manifold(2, 8)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    L = dl.hodge_laplacian(V0)
    A = Shifted(L)
    u = random_form(V0, 2)
    problem = dl.LinearProblem(A, A(u))
    problem.set_preconditioner(L + dl.identity(V0))
    solver = dl.LinearSolver(matrix_free=True, rtol=1e-12)
    solver.problem = problem
    x = V0.zeros()
    assert solver.solve(x).converged
    assert diff(x, u) < 1e-8


def test_affine_composed_operator():
    M = manifold(2, 8)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    L = dl.hodge_laplacian(V0) + dl.identity(V0)
    c = random_form(V0, 4)
    u = dl.Expr.argument(V0, "u")
    G = dl.ComposedOperator(L(u) + dl.Expr.parameter(c, "c"), [u])
    assert G.structure == dl.Structure.AFFINE
    exact = random_form(V0, 5)
    problem = dl.LinearProblem(G, G(exact))
    solver = dl.LinearSolver(rtol=1e-12)
    solver.problem = problem
    x = V0.zeros()
    solver.solve(x)
    assert diff(x, exact) < 1e-8


def test_divergence():
    M = manifold(2, 8)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    problem = dl.LinearProblem(dl.hodge_laplacian(V0) + dl.identity(V0), random_form(V0))
    solver = dl.LinearSolver(rtol=1e-14, max_it=2, prefix="pydiv_")
    solver.problem = problem
    with pytest.raises(RuntimeError, match="diverged"):
        solver.solve(V0.zeros())
    quiet = dl.LinearSolver(rtol=1e-14, max_it=2, throw_on_divergence=False)
    quiet.problem = problem
    r = quiet.solve(V0.zeros())
    assert not r.converged and r.reason < 0 and r.iterations == 2
    with pytest.raises(TypeError):
        dl.LinearProblem(dl.ExteriorDerivative(V0), random_form(M.space(1, dl.Orientation.STRAIGHT)))
