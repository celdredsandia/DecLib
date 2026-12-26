"""Linear problems and solvers from Python."""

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
    b = A.ranges.zeros()
    b[1] = random_form(A.ranges[1], 3)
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


# ---------------------------------------------------------------- nonlinear


class Cubic(dl.NonlinearOperator):
    """F(u) = L u + u^3, implemented in Python."""

    def __init__(self, V):
        self.domain = self.range = V
        self.L = dl.hodge_laplacian(V)
        self.w = dl.Wedge(V, V, dl.CupProduct())

    def apply(self, x, y):
        self.L.apply(x, y)
        y.axpy(1.0, self.w(self.w(x, x), x))

    def jacobian(self, x):
        return self.L + 3.0 * self.w.fix_left(self.w(x, x))


def test_newton_with_a_python_operator():
    M = manifold(2, 8)
    V = M.space(0, dl.Orientation.STRAIGHT)
    F = Cubic(V)
    ustar = V.from_function(lambda x, y: 0.5 * math.sin(2 * math.pi * x) * math.cos(2 * math.pi * y))
    problem = dl.NonlinearProblem(F, F(ustar))
    assert problem.resolved_jacobian_mode == dl.JacobianMode.EXACT
    solver = dl.NonlinearSolver(rtol=1e-12, atol=1e-12, linear_rtol=1e-12)
    solver.problem = problem
    assert isinstance(solver.snes, PETSc.SNES) and isinstance(solver.ksp, PETSc.KSP)
    u = V.zeros()
    r = solver.solve(u)
    assert r.converged and r.iterations <= 10 and r.linear_iterations > 0
    assert diff(u, ustar) < 1e-8

    # Backward Euler steps Y + h F(Y) = u with the same solver.
    assert problem.sigma == 0 and problem.tau == 1
    h = 0.01
    problem.set_coefficients(1.0, h)
    u = ustar.copy()
    for _ in range(2):
        problem.rhs.vec.setArray(u.vec.getArray(readonly=True))
        Y = u.copy()
        assert solver.solve(Y).converged
        res = F(Y)
        res *= h
        res += Y
        res -= u
        assert res.norm("max") < 1e-10
        assert diff(problem.residual(Y), res) < 1e-13
        u = Y
    with pytest.raises(TypeError):
        dl.NonlinearProblem(F, M.space(1, dl.Orientation.STRAIGHT).zeros())


def test_composed_problem_with_essential_conditions():
    def g(x, y):
        return 1.0 + x * y

    M = manifold(2, 8, boundary=dl.Boundary.GHOSTED)
    V = M.space(0, dl.Orientation.STRAIGHT).with_essential([dl.EssentialCondition(dl.BoundaryRegion.all(), g)])
    u = dl.Expr.argument(V, "u")
    F = dl.ComposedOperator(dl.hodge_laplacian(V)(u) + u * u * u, [u])
    ustar = V.from_function(g)
    for mode in (dl.JacobianMode.EXACT, dl.JacobianMode.EXACT_MATRIX_FREE, dl.JacobianMode.FINITE_DIFFERENCE,
                 dl.JacobianMode.APPROXIMATE):
        problem = dl.NonlinearProblem(F, F(ustar))
        problem.jacobian_mode = mode
        solver = dl.NonlinearSolver(rtol=1e-12, atol=1e-13, linear_rtol=1e-12)
        solver.problem = problem
        x = V.zeros()
        assert solver.solve(x).converged
        assert diff(x, ustar) < 1e-8


def test_weno_advection_modes():
    scheme = dl.ExtrusionScheme(dl.Reconstruction.WENO5)
    M = manifold(2, 12, stencil_width=scheme.stencil_width)
    P = M.space(0, dl.Orientation.TWISTED)
    X = dl.ExteriorDerivative(P)(P.from_function(lambda x, y: math.sin(2 * math.pi * x) * math.sin(2 * math.pi * y)
                                                 / (2 * math.pi)))
    V = M.space(2, dl.Orientation.TWISTED)
    L = dl.LieDerivative(X, V, scheme)
    q0 = V.from_function(lambda x, y: 1 + math.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.02))
    problem = dl.NonlinearProblem(L, q0)
    # The chain rule through the domain-mean epsilon of the preset gives the exact Jacobian; it couples every cell
    # (dense once assembled), so "auto" applies it matrix-free, preconditioned by the sparse Picard Jacobian.
    assert L.has_exact_jacobian and L.has_dense_jacobian
    assert problem.resolved_jacobian_mode == dl.JacobianMode.EXACT_MATRIX_FREE
    problem.set_coefficients(1.0, 1.0 / 12)
    its = {}
    for mode in (dl.JacobianMode.APPROXIMATE, dl.JacobianMode.AUTO):
        problem.jacobian_mode = mode
        solver = dl.NonlinearSolver(rtol=1e-10, atol=1e-13, stol=0.0, linear_rtol=1e-10)
        solver.problem = problem
        q = q0.copy()
        its[mode] = solver.solve(q).iterations
        res = L(q)
        res *= 1.0 / 12
        res += q
        res -= q0
        assert res.norm("max") < 1e-9 * q0.norm("max")
    # Approximate keeps the frozen weights (Picard): slower than Newton.
    assert its[dl.JacobianMode.AUTO] < its[dl.JacobianMode.APPROXIMATE]
    # With the MP clip (branches) Newton uses the derivative of the active branch.
    mp = dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=dl.ReconstructionOptions(
        5, dl.WenoWeights.JIANG_SHU, epsilon_scale=dl.EpsilonScale.DOMAIN_MEAN, monotonicity_preserving=True))
    C = dl.LieDerivative(X, V, mp)
    assert not C.has_exact_jacobian
    clipped = dl.NonlinearProblem(C, q0)
    clipped.set_coefficients(1.0, 1.0 / 12)
    clipped.jacobian_mode = dl.JacobianMode.PIECEWISE
    solver = dl.NonlinearSolver(rtol=1e-10, atol=1e-13, stol=0.0, linear_rtol=1e-10)
    solver.problem = clipped
    q = q0.copy()
    solver.solve(q)
    res = C(q)
    res *= 1.0 / 12
    res += q
    res -= q0
    assert res.norm("max") < 1e-9 * q0.norm("max")


def test_piecewise_newton_for_weno_z_advection():
    # A backward Euler step of WENO5-Z advection: Newton with the derivative of the active branch reaches the
    # Picard solution (the flux node linearized with frozen weights) in fewer steps.
    scheme = dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=dl.ReconstructionOptions(5, dl.WenoWeights.Z))
    M = manifold(2, 12, stencil_width=scheme.stencil_width)
    XS = M.space(1, dl.Orientation.TWISTED)
    V = M.space(2, dl.Orientation.TWISTED)
    X = XS.from_function(lambda x, y: [1 + 0.3 * math.sin(2 * math.pi * y), 0.5],
                         kind=dl.FieldKind.N_MINUS_ONE_FORM)
    h0 = V.from_function(lambda x, y: 1 + 0.2 * math.sin(2 * math.pi * x)
                         + 0.5 * math.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.01))
    h = dl.Expr.argument(V, "h")
    ip = dl.InteriorProduct(XS, V, scheme)
    flux = ip(dl.Expr.parameter(X, "X"), h).linearized(dl.Linearization.APPROXIMATE)
    L = dl.ComposedOperator(dl.ExteriorDerivative(ip.range)(flux), [h])
    assert L.derivative_quality(1) in (dl.DerivativeQuality.EXACT, dl.DerivativeQuality.PIECEWISE)
    dt = 1.0 / 12
    solutions, its = {}, {}
    for mode in (dl.JacobianMode.APPROXIMATE, dl.JacobianMode.PIECEWISE):
        problem = dl.NonlinearProblem(L, h0)
        problem.set_coefficients(1.0, dt)
        problem.jacobian_mode = mode
        solver = dl.NonlinearSolver(rtol=1e-10, atol=1e-12, stol=0.0, linear_rtol=1e-12, max_it=100)
        solver.problem = problem
        q = h0.copy()
        result = solver.solve(q)
        assert result.converged
        res = L(q)
        res *= dt
        res += q
        res -= h0
        assert res.norm("max") < 1e-9 * h0.norm("max")
        solutions[mode], its[mode] = q, result.iterations
    assert diff(solutions[dl.JacobianMode.PIECEWISE], solutions[dl.JacobianMode.APPROXIMATE]) < 1e-8
    assert its[dl.JacobianMode.PIECEWISE] < its[dl.JacobianMode.APPROXIMATE]


def test_nonlinear_block_system():
    M = manifold(2, 8)
    V = M.space(0, dl.Orientation.STRAIGHT)
    u, v = dl.Expr.argument(V, "u"), dl.Expr.argument(V, "v")
    F = dl.ComposedOperator([dl.hodge_laplacian(V)(u) + u + v, v - u * u * u], [u, v])
    xs = F.domain_space.zeros()
    xs[0] = random_form(V, 1)
    xs[1] = random_form(V, 2)
    b = F.range_space.zeros()
    F.apply(xs, b)
    problem = dl.NonlinearProblem(F, b)
    solver = dl.NonlinearSolver(rtol=1e-12, atol=1e-13, linear_rtol=1e-12)
    solver.problem = problem
    assert solver.ksp.getPC().getType() == "fieldsplit"
    x = F.domain_space.zeros()
    assert solver.solve(x).converged
    d = x.copy()
    d -= xs
    assert d.norm("max") < 1e-8
    J = problem.jacobian(xs)
    assert J.rows == 2 and J.cols == 2


def test_nonlinear_divergence():
    M = manifold(2, 8)
    V = M.space(0, dl.Orientation.STRAIGHT)
    problem = dl.NonlinearProblem(Cubic(V), random_form(V))
    solver = dl.NonlinearSolver(rtol=1e-14, atol=1e-30, stol=0.0, max_it=1)
    solver.problem = problem
    x = V.zeros()
    x.fill(1.0)
    with pytest.raises(RuntimeError, match="diverged"):
        solver.solve(x)
    quiet = dl.NonlinearSolver(rtol=1e-14, atol=1e-30, stol=0.0, max_it=1, throw_on_divergence=False)
    quiet.problem = problem
    y = V.zeros()
    y.fill(1.0)
    r = quiet.solve(y)
    assert not r.converged and r.iterations == 1


def test_transpose_solve_with_essential_conditions():
    # A = L D is not symmetric; the transposed solve is the adjoint of the solution map.
    M = manifold(2, 8, boundary=dl.Boundary.GHOSTED)
    V = M.space(0, dl.Orientation.STRAIGHT).with_essential([dl.EssentialCondition(dl.BoundaryRegion.all(), lambda x, y: 0.0)])
    w = dl.pointwise.constant(V, 2.0)
    w.axpy(0.5, random_form(V, 1))
    A = dl.hodge_laplacian(V) @ dl.diagonal(w)
    solver = dl.LinearSolver(rtol=1e-13)
    solver.problem = dl.LinearProblem(A, V.zeros())
    b1, b2 = random_form(V, 2), random_form(V, 3)
    x1, x2 = V.zeros(), V.zeros()
    assert solver.solve(x1, b1).converged
    assert solver.solve_transpose(x2, b2).converged
    lhs, rhs = x1.vec.dot(b2.vec), b1.vec.dot(x2.vec)
    assert abs(lhs - rhs) < 1e-9 * (x1.vec.norm() * b2.vec.norm() + b1.vec.norm() * x2.vec.norm())
    # The constrained values of the solution are zero.
    assert diff(x2.boundary_values(), x2.boundary_values().space.zeros()) == 0


def test_transpose_solve_of_a_block_system():
    M = manifold(2, 8, boundary=dl.Boundary.GHOSTED)
    V = M.space(0, dl.Orientation.STRAIGHT)
    L = dl.hodge_laplacian(V)
    I = dl.identity(V)
    A = dl.MultiOperator([[L + I, 0.5 * I], [None, L + 2.0 * I]])
    solver = dl.LinearSolver(rtol=1e-12)
    solver.problem = dl.LinearProblem(A, A.ranges.zeros())
    b = A.ranges.zeros()
    b[0], b[1] = random_form(V, 4), random_form(V, 5)
    x = A.domains.zeros()
    assert solver.solve_transpose(x, b).converged
    At = A.T
    res = At(x)
    res -= b
    assert res.norm("max") < 1e-9 * b.norm("max")


def test_nested_field_splits():
    M = manifold(2, 8)
    V = M.space(0, dl.Orientation.STRAIGHT)
    L = dl.hodge_laplacian(V)
    I = dl.identity(V)
    W = dl.MultiFormSpace([V, V, V], ["u", "p", "c"])
    A = dl.MultiOperator([[L + I, 0.1 * I, None], [0.1 * I, L + I, None], [None, 0.2 * I, L + 3.0 * I]], W)
    b = W.zeros()
    for i in range(3):
        b[i] = random_form(V, 6 + i)
    solver = dl.LinearSolver(prefix="pynest_", rtol=1e-10, field_splits=[["u", "p"], ["c"]])
    solver.problem = dl.LinearProblem(A, b)
    pc = solver.ksp.getPC()
    assert pc.getType() == "fieldsplit"
    x = W.zeros()
    assert solver.solve(x).converged
    outer = pc.getFieldSplitSubKSP()
    assert [k.getOptionsPrefix() for k in outer] == ["pynest_fieldsplit_u_p_", "pynest_fieldsplit_c_"]
    assert outer[0].getPC().getType() == "fieldsplit"
    inner = outer[0].getPC().getFieldSplitSubKSP()
    assert [k.getOptionsPrefix() for k in inner] == ["pynest_fieldsplit_u_p_fieldsplit_u_",
                                                     "pynest_fieldsplit_u_p_fieldsplit_p_"]
    res = A(x)
    res -= b
    assert res.norm("max") < 1e-8 * b.norm("max")
    with pytest.raises(TypeError):
        bad = dl.LinearSolver(field_splits=[["u"], ["c"]])
        bad.problem = dl.LinearProblem(A, b)


def mixed_poisson(mapping, N=8):
    M = manifold(2, N, boundary=dl.Boundary.GHOSTED, mapping=mapping)
    Vs = M.space(1, primal_of(mapping))
    d = dl.ExteriorDerivative(Vs)
    s0, s1 = dl.HodgeStar(Vs), dl.HodgeStar(d.range)
    W = dl.MultiFormSpace([Vs, d.range], ["sigma", "u"])
    return dl.MultiOperator([[s0, d.pairing_adjoint() @ s1], [s1 @ d, None]], W), s1


def test_schur_complement_helper():
    A, _ = mixed_poisson(dl.GridMapping.straight_on_primal())
    S = dl.schur_complement(A)
    want = -1.0 * (A.block(1, 0) @ dl.inverse(A.block(0, 0)) @ A.block(0, 1))
    u = random_form(A.domains[1], 9)
    assert diff(S(u), want(u)) < 1e-12 * want(u).norm("max")
    assert S.domain.same_type_as(A.domains[1]) and S.range.same_type_as(A.ranges[1])
    # A first diagonal block that is not diagonal has no exact Schur complement.
    B = dl.MultiOperator([[A.block(0, 0) @ dl.hodge_laplacian(A.domains[0]), A.block(0, 1)], [A.block(1, 0), None]])
    with pytest.raises(TypeError):
        dl.schur_complement(B)


def test_nonlinear_schur_preconditioner_follows_the_iterate():
    A, s1 = mixed_poisson(dl.GridMapping.straight_on_primal())
    W = A.domains
    s, u = dl.Expr.argument(W[0], "sigma"), dl.Expr.argument(W[1], "u")
    F = dl.ComposedOperator([A.block(0, 0)(s) + A.block(0, 1)(u), A.block(1, 0)(s) - 0.5 * s1(u * u * u)], [s, u])
    xs = F.domain_space.zeros()
    # Rough data that depends on position only, so it is the same on any number of ranks.
    def rough(x, y, seed):
        return 2.0 * math.modf(abs(math.sin(12.9898 * x + 78.233 * y + seed)) * 43758.5453)[0] - 1.0

    xs[0] = W[0].from_function(lambda x, y: (rough(x, y, 1.0), rough(x, y, 2.0)), kind=dl.FieldKind.ONE_FORM, order=1)
    xs[1] = W[1].from_function(lambda x, y: rough(x, y, 3.0), order=1)
    b = F.range_space.zeros()
    F.apply(xs, b)
    problem = dl.NonlinearProblem(F, b)
    built = []

    def build(J):
        built.append(J)
        return dl.schur_complement(J)

    problem.set_schur_preconditioner(build)
    opts = PETSc.Options()
    # The splits of a composed operator's arguments are numbered 0, 1 (not named after the arguments).
    settings = {
        "pynl_ksp_type": "fgmres",
        "pynl_pc_fieldsplit_schur_fact_type": "full",
        "pynl_fieldsplit_0_ksp_type": "preonly",
        "pynl_fieldsplit_0_pc_type": "jacobi",
        "pynl_fieldsplit_1_ksp_type": "gmres",
        "pynl_fieldsplit_1_ksp_rtol": "1e-13",
        "pynl_fieldsplit_1_ksp_gmres_restart": "300",
        "pynl_fieldsplit_1_pc_type": "jacobi",
    }
    for k, v in settings.items():
        opts[k] = v
    try:
        solver = dl.NonlinearSolver(prefix="pynl_", rtol=1e-11, atol=1e-12, linear_rtol=1e-10)
        solver.problem = problem
        x = F.domain_space.zeros()
        r = solver.solve(x)
    finally:
        for k in settings:
            opts.delValue(k)
    assert r.converged and len(built) == 1
    assert r.linear_iterations <= 2 * r.iterations
    d = x.copy()
    d -= xs
    assert d.norm("max") < 1e-7 * max(1.0, xs.norm("max"))
    V0 = manifold(2, 4).space(0, dl.Orientation.STRAIGHT)
    single = dl.NonlinearProblem(Cubic(V0), V0.zeros())
    with pytest.raises(TypeError):
        single.set_schur_preconditioner(dl.schur_complement)


def test_preconditioner_builder_follows_the_iterate():
    M = manifold(2, 8, boundary=dl.Boundary.GHOSTED)
    V = M.space(0, dl.Orientation.STRAIGHT)
    F = Cubic(V)
    us = random_form(V, 12)
    us.fill(0.0)
    us.axpy(1.0, dl.pointwise.constant(V, 1.5))
    us.axpy(0.3, random_form(V, 12))
    b = V.zeros()
    F.apply(us, b)
    problem = dl.NonlinearProblem(F, b)
    problem.jacobian_mode = dl.JacobianMode.FINITE_DIFFERENCE
    cube = dl.PointwiseMap.power(V, 3)
    built = []

    def build(x):
        built.append(x)
        return F.L + cube.jacobian(x)

    problem.set_preconditioner_builder(build)
    solver = dl.NonlinearSolver(rtol=1e-12, atol=1e-13, linear_rtol=1e-10)
    solver.problem = problem
    x = V.zeros()
    x.fill(1.0)
    r = solver.solve(x)
    assert r.converged and len(built) == 1
    assert isinstance(built[0], dl.Form)
    assert diff(x, us) < 1e-8 * us.norm("max")


def test_composed_chains_are_fused():
    M = manifold(2, 8)
    V = M.space(0, dl.Orientation.STRAIGHT)
    u = dl.Expr.argument(V, "u")
    # The argument and one fused kernel.
    G = dl.ComposedOperator(dl.pointwise.exp(2.0 * u) * u - u, [u])
    assert G.num_nodes == 2
    a = random_form(V, 13)
    want = dl.pointwise.exp(2.0 * a) * a - a
    assert diff(G(a), want) < 1e-13 * want.norm("max")


def test_natural_conditions_on_the_space():
    a, b = 0.9 * math.pi, 1.3 * math.pi

    def u(x, y):
        return math.sin(a * x + 0.3) * math.sin(b * y + 0.4)

    def star_du(x, y):
        # *(u_x dx + u_y dy) = -u_y dx + u_x dy
        ux = a * math.cos(a * x + 0.3) * math.sin(b * y + 0.4)
        uy = b * math.sin(a * x + 0.3) * math.cos(b * y + 0.4)
        return [-uy, ux]

    lam = a * a + b * b

    def error(N, orientation):
        M = manifold(2, N, boundary=dl.Boundary.GHOSTED)
        V = M.space(0, orientation)
        if V.complex == dl.Complex.PRIMAL:
            # tr u on the low faces, the flux tr *du on the high faces.
            V = V.with_essential([dl.EssentialCondition(dl.BoundaryRegion.face(axis, dl.Side.LOW), u) for axis in (0, 1)])
            V = V.with_natural([dl.NaturalCondition(dl.BoundaryRegion.face(axis, dl.Side.HIGH), star_derivative_value=star_du,
                                                    star_derivative_kind=dl.FieldKind.ONE_FORM) for axis in (0, 1)])
        else:
            V = V.with_natural([dl.NaturalCondition(value=u)])
        assert len(V.natural_conditions) in (1, 2)
        x_ = dl.Expr.argument(V, "u")
        G = dl.ComposedOperator(dl.hodge_laplacian(x_), [x_])
        problem = dl.LinearProblem(G, V.from_function(lambda x, y: lam * u(x, y)))
        solver = dl.LinearSolver(rtol=1e-12)
        solver.problem = problem
        x = V.zeros()
        assert solver.solve(x).converged
        exact = V.from_function(u)
        if V.complex == dl.Complex.DUAL:
            # The solver writes the declared data into the solution.
            assert diff(x.boundary_values(), V.boundary_space().from_function(u)) < 1e-12
        return diff(x, exact)

    for o in (dl.Orientation.STRAIGHT, dl.Orientation.TWISTED):
        assert math.log2(error(16, o) / error(32, o)) > 1.8

    M = manifold(2, 8, boundary=dl.Boundary.GHOSTED)
    with pytest.raises(TypeError):
        M.space(0, dl.Orientation.STRAIGHT).with_natural([dl.NaturalCondition(value=u)])
    terms = dl.hodge_laplacian_terms(dl.Expr.argument(M.space(1, dl.Orientation.STRAIGHT)))
    assert terms.codifferential.space.type.degree == 0
    assert terms.derivative_of_codifferential is not None and terms.codifferential_of_derivative is not None
    s = dl.codifferential(dl.Expr.argument(M.space(2, dl.Orientation.STRAIGHT)))
    assert s.space.type.degree == 1


def coupled(V):
    u, v = dl.Expr.argument(V, "u"), dl.Expr.argument(V, "v")
    return dl.ComposedOperator([dl.hodge_laplacian(V)(u) + u + v, v - u * u * u], [u, v])


@pytest.mark.parametrize("linearization", ["exact", "picard", "none"])
def test_nonlinear_operator_from_functions_on_multi_forms(linearization):
    M = manifold(2, 8)
    V = M.space(0, dl.Orientation.STRAIGHT)
    F = coupled(V)
    picard = dl.MultiOperator([[dl.hodge_laplacian(V) + dl.identity(V), dl.identity(V)], [None, dl.identity(V)]])
    calls = []

    def apply(x, y):
        calls.append(1)
        F.apply(x, y)

    G = dl.NonlinearOperator.from_functions(
        F.domain_space, F.range_space, apply,
        jacobian=(lambda x: F.jacobian(x)) if linearization == "exact" else None,
        approximate=(lambda x: picard) if linearization == "picard" else None,
        name="coupled")
    assert G.has_exact_jacobian == (linearization == "exact")
    assert G.has_approximate_jacobian == (linearization != "none")
    assert G.structure == dl.Structure.NONLINEAR and G.name == "coupled"
    xs = F.domain_space.zeros()
    xs[0] = random_form(V, 1)
    xs[1] = random_form(V, 2)
    b = G(xs)
    problem = dl.NonlinearProblem(G, b)
    exact = linearization == "exact"
    solver = dl.NonlinearSolver(rtol=1e-12 if exact else 1e-10, atol=1e-13 if exact else 1e-11,
                                linear_rtol=1e-12 if exact else 1e-6)
    solver.problem = problem
    if linearization == "none":
        assert solver.ksp.getPC().getType() == "none"
    x = F.domain_space.zeros()
    assert solver.solve(x).converged
    assert calls
    d = x.copy()
    d -= xs
    assert d.norm("max") < 1e-7
    if exact:
        v = F.domain_space.zeros()
        v[0] = random_form(V, 7)
        v[1] = random_form(V, 8)
        r = G.check_jacobian(xs, v, h0=1e-3, n=3)
        assert math.log2(r[1] / r[2]) == pytest.approx(2.0, abs=0.1)
    elif linearization == "none":
        with pytest.raises(TypeError):
            G.jacobian(xs)
    else:  # without an exact Jacobian, jacobian() is the linearization it has
        assert G.jacobian(xs).rows == 2


def test_nonlinear_operator_as_a_linear_problem():
    M = manifold(2, 8)
    V = M.space(0, dl.Orientation.STRAIGHT)
    A = dl.MultiOperator([[dl.hodge_laplacian(V) + dl.identity(V), dl.identity(V)], [None, dl.identity(V)]])
    c = A.ranges.zeros()
    c[0] = random_form(V, 3)
    c[1] = random_form(V, 4)

    def apply(x, y):
        A.apply(x, y)
        y -= c

    G = dl.NonlinearOperator.from_functions(A.domains, A.ranges, apply, jacobian=lambda x: A,
                                            structure=dl.Structure.AFFINE)
    b = A.ranges.zeros()
    b[0] = random_form(V, 5)
    b[1] = random_form(V, 6)
    solver = dl.LinearSolver(rtol=1e-12)
    solver.problem = dl.LinearProblem(G, b)
    x = A.domains.zeros()
    solver.solve(x)
    r = G(x)
    r -= b
    assert r.norm("max") < 1e-9 * max(1.0, b.norm("max"))
    with pytest.raises(TypeError):
        dl.LinearProblem(dl.NonlinearOperator.from_functions(A.domains, A.ranges, apply), b)
    with pytest.raises(TypeError):
        dl.LinearProblem(G, b[0])
    C = dl.NonlinearOperator.from_composed(coupled(V))
    assert C.has_exact_jacobian and C.structure == dl.Structure.NONLINEAR


@pytest.mark.parametrize("exact", [True, False])
def test_nonlinear_operator_from_functions_on_forms(exact):
    M = manifold(2, 8)
    V = M.space(0, dl.Orientation.STRAIGHT)
    L = dl.hodge_laplacian(V)
    cube = dl.PointwiseMap.power(V, 3)

    def apply(x, y):
        L.apply(x, y)
        y += cube(x)

    F = dl.NonlinearOperator.from_functions(V, V, apply,
                                            jacobian=(lambda x: L + cube.jacobian(x)) if exact else None)
    assert F.domain is V and F.has_exact_jacobian == exact and F.has_approximate_jacobian == exact
    us = random_form(V, 3)
    f = F(us)
    problem = dl.NonlinearProblem(F, f)
    solver = dl.NonlinearSolver(rtol=1e-12 if exact else 1e-10, atol=1e-14 if exact else 1e-12,
                                linear_rtol=1e-12 if exact else 1e-6)
    solver.problem = problem
    u = V.zeros()
    u.fill(1.0)
    assert solver.solve(u).converged
    assert diff(u, us) < 1e-7
    # The same operator on one-component multi-forms.
    x = dl.MultiFormSpace([V]).zeros()
    x[0] = us
    if exact:
        y = x.space.zeros()
        F.apply(x, y)
        assert diff(y[0], f) < 1e-13


def test_first_jacobian_at_a_given_point():
    # A Jacobian that is not defined at zero: set_problem assembles the first matrices at the given point.
    M = manifold(2, 8)
    V = M.space(0, dl.Orientation.STRAIGHT)
    L = dl.hodge_laplacian(V)
    cube = dl.PointwiseMap.power(V, 3)

    def apply(x, y):
        L.apply(x, y)
        y += cube(x)

    def jacobian(x):
        if x.norm("max") == 0:
            raise ValueError("the Jacobian is not defined at zero")
        return L + cube.jacobian(x)

    F = dl.NonlinearOperator.from_functions(V, V, apply, jacobian=jacobian)
    us = random_form(V, 3)
    problem = dl.NonlinearProblem(F, F(us))
    with pytest.raises(Exception):
        dl.NonlinearSolver(prefix="pz_").problem = problem
    solver = dl.NonlinearSolver(prefix="pp_", rtol=1e-12, atol=1e-14, linear_rtol=1e-12)
    u = V.zeros()
    u.fill(1.0)
    solver.set_problem(problem, u)
    assert solver.problem is problem
    assert solver.solve(u).converged
    assert diff(u, us) < 1e-7


def test_safeguarded_anderson():
    # x - F(x) with F = h (L x + x + x^3) - b contracts slowly; Anderson converges.
    M = manifold(2, 8)
    V = M.space(0, dl.Orientation.STRAIGHT)
    L = dl.hodge_laplacian(V)
    x = dl.Expr.argument(V, "x")
    h = 1.0 / 600
    F = dl.ComposedOperator(h * (L(x) + x + x * x * x), [x])
    ustar = V.from_function(lambda *c: 0.5 * math.sin(2 * math.pi * c[0]) + 0.2)
    problem = dl.NonlinearProblem(F, F(ustar))

    def solve(anderson, max_it=400):
        solver = dl.NonlinearSolver(rtol=1e-10, atol=1e-13, stol=0.0, max_it=max_it, throw_on_divergence=False,
                                    anderson=anderson)
        solver.problem = problem
        u = V.zeros()
        return solver.solve(u), u

    plain, _ = solve(dl.AndersonOptions(depth=1, delay=1000), 200)
    assert not plain.converged
    r, u = solve(dl.AndersonOptions(depth=5))
    assert r.converged and r.iterations < 200 and r.rejected_steps == 0
    d = u.copy()
    d -= ustar
    assert d.norm("max") < 1e-6
    seen = []

    def check(xm):
        seen.append(xm[0].norm("max"))
        return False

    r, _ = solve(dl.AndersonOptions(depth=3, delay=2, admissible=check), 30)
    assert r.rejected_steps == len(seen) == 28
