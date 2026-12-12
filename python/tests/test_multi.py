"""Multi-form spaces, multi-forms and block operators from Python (serial)."""

import numpy as np
import pytest

import declib as dl
from declib import pointwise as pw

from test_contract import manifold, random_form


def random_multi(W, seed=0):
    x = W.zeros()
    x.vec.setArray(np.random.default_rng(seed).uniform(-1, 1, W.local_size))
    return x


def multi_diff(a, b):
    d = a.copy()
    d -= b
    return d.norm("max")


def check_multi(A, tol=1e-11):
    """The contract for a block operator: transpose, shell, MATNEST and monolithic assembly, pairing adjoint."""
    x, w = random_multi(A.domains, 1), random_multi(A.ranges, 2)
    y = A(x)
    z = A.domains.zeros()
    A.apply_transpose(w, z)
    scale = 1 + y.norm() * w.norm() + x.norm() * z.norm()
    assert abs(y.dot(w) - x.dot(z)) < tol * scale
    for M in (A.shell(), A.assemble(), A.assemble("aijkokkos")):
        ym = A.ranges.zeros()
        M.mult(x.vec, ym.vec)
        assert multi_diff(ym, y) < tol * (1 + y.norm("max"))
    for mat_type in ("nest", "aijkokkos"):
        T = A.assemble_transpose(mat_type)
        zt = A.domains.zeros()
        T.mult(w.vec, zt.vec)
        assert multi_diff(zt, z) < tol * (1 + z.norm("max"))
        R = A.assemble(mat_type)
        A.assemble_into(R)
        yr = A.ranges.zeros()
        R.mult(x.vec, yr.vec)
        assert multi_diff(yr, y) < tol * (1 + y.norm("max"))
    beta = random_multi(A.ranges.dual_space(), 3)
    ad = A.pairing_adjoint()(beta)
    lhs = sum(dl.TopologicalPairing(A.ranges[i])(y[i], beta[i]) for i in range(A.rows))
    rhs = sum(dl.TopologicalPairing(A.domains[j])(x[j], ad[j]) for j in range(A.cols))
    assert abs(lhs - rhs) < tol * (1 + abs(lhs))


def mixed_laplacian(M):
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    d = dl.ExteriorDerivative(V0)
    s0, s1 = dl.HodgeStar(V0), dl.HodgeStar(d.range)
    return dl.MultiOperator([[s0, d.pairing_adjoint() @ s1], [s1 @ d, None]])


def test_components_are_views():
    M = manifold(2, 4)
    V0, V1 = M.space(0, dl.Orientation.STRAIGHT), M.space(1, dl.Orientation.TWISTED)
    W = dl.MultiFormSpace([V0, V1], ["p", "u"])
    assert len(W) == 2 and W.names == ("p", "u") and W["u"] is V1 and list(W) == [V0, V1]
    assert W.global_size == V0.global_size + V1.global_size
    x = W.zeros()
    x["u"].fill(2.0)
    assert x.vec.sum() == pytest.approx(2.0 * V1.global_size)
    x.vec.set(3.0)
    assert x[0].norm("max") == 3.0
    r = random_form(V1, 4)
    x[1] = r
    d = x[1].copy()
    d -= r
    assert d.norm("max") == 0
    sub = x.vec.getSubVector(W.global_is("u"))
    assert np.array_equal(sub.getArray(readonly=True), r.vec.getArray(readonly=True))
    x.vec.restoreSubVector(W.global_is("u"), sub)
    y = x.copy().scale(2.0)
    assert y.norm("max") == pytest.approx(2 * x.norm("max"))
    v = W.view_of(y.vec)
    assert multi_diff(v, y) == 0
    with pytest.raises(TypeError):
        dl.MultiFormSpace([V0, V1], ["a", "a"])
    with pytest.raises(TypeError):
        x[0] = r


@pytest.mark.parametrize("boundary", [dl.Boundary.PERIODIC, dl.Boundary.NONE])
@pytest.mark.parametrize("n", [1, 2, 3])
def test_block_operator_contract(n, boundary):
    M = manifold(n, 4, boundary)
    A = mixed_laplacian(M)
    assert A.rows == 2 and A.cols == 2 and A.block(1, 1) is None
    check_multi(A)
    check_multi(A.T)
    check_multi(A.T @ A)
    x = random_multi(A.domains, 5)
    s = (A + 2.0 * A - A)(x)
    want = A(x).scale(2.0)
    assert multi_diff(s, want) < 1e-12 * (1 + want.norm("max"))
    I = dl.identity(A.domains)
    assert I.is_identity and multi_diff(I(x), x) == 0
    D = dl.block_diag([dl.HodgeStar(A.domains[0]), dl.HodgeStar(A.domains[1])])
    assert D.is_diagonal and not D.is_identity
    check_multi(D)


def test_essential_conditions_on_a_mixed_system():
    M = manifold(2, 5, dl.Boundary.NONE)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    Vc = V0.with_essential([dl.EssentialCondition(dl.BoundaryRegion.all(), lambda x, y: 1.0 + x * y)])
    L = dl.hodge_laplacian(Vc)
    A = dl.block_diag([L, dl.HodgeStar(M.space(2, dl.Orientation.STRAIGHT))])
    W = A.domains
    assert W.essential_is().getSize() > 0
    for mat_type in ("nest", "aijkokkos"):
        Am = A.assemble(mat_type)
        x, b = W.zeros(), random_multi(W, 6)
        x1, b1 = Vc.zeros(), b[0].copy()
        dl.apply_essential(W, Am, x, b)
        # The single-space system gives the same first component.
        dl.apply_essential(Vc, L.assemble(), x1, b1)
        d = x[0].copy()
        d -= x1
        assert d.norm("max") == 0
        d = b[0].copy()
        d -= b1
        assert d.norm("max") < 1e-12 * (1 + b1.norm("max"))


def test_composed_operators_with_several_outputs():
    M = manifold(2, 8, stencil_width=3)
    V0, V1 = M.space(0, dl.Orientation.STRAIGHT), M.space(1, dl.Orientation.STRAIGHT)
    d0, d1 = dl.ExteriorDerivative(V0), dl.ExteriorDerivative(V1)
    w = dl.Wedge(V0, V1, dl.CupProduct())
    p, u = dl.Expr.argument(V0, "p"), dl.Expr.argument(V1, "u")
    outs = [p * p + 0.5 * p, w(p, u) + d0(p), d1(u)]
    G = dl.ComposedOperator(outs, [p, u], "coupled")
    assert G.num_outputs == 3 and len(G.domain_space) == 2 and len(G.range_space) == 3
    x = random_multi(G.domain_space, 7)
    y = G(x)
    for i, o in enumerate(outs):
        yi = dl.ComposedOperator(o, [p, u])(x[0], x[1])
        d = y[i].copy()
        d -= yi
        assert d.norm("max") < 1e-13 * (1 + yi.norm("max"))
    assert multi_diff(G(x[0], x[1]), y) == 0
    J = G.jacobian(x)
    assert J.block(0, 1) is None and J.block(2, 0) is None
    check_multi(J)
    v, wv = random_multi(G.domain_space, 8), random_multi(G.range_space, 9)
    jv = G.range_space.zeros()
    G.apply_jacobian(x, v, jv)
    assert multi_diff(jv, J(v)) < 1e-13 * (1 + jv.norm("max"))
    z, zj = G.domain_space.zeros(), G.domain_space.zeros()
    G.apply_jacobian_transpose(x, wv, z)
    J.apply_transpose(wv, zj)
    assert multi_diff(z, zj) < 1e-13 * (1 + z.norm("max"))
    r = []
    for h in (1e-2, 5e-3, 2.5e-3):
        xh = x.copy().axpy(h, v)
        e = G(xh)
        e -= y
        e.axpy(-h, jv)
        r.append(e.norm())
    assert r[0] / r[1] > 3.5 and r[1] / r[2] > 3.5
    with pytest.raises(TypeError):
        G.as_nonlinear()
    # Linear operators of several outputs.
    s0, s1 = dl.HodgeStar(V0), dl.HodgeStar(V1)
    q = dl.Expr.argument(V1, "q")
    Lc = dl.ComposedOperator([s0(p) + (d0.pairing_adjoint() @ s1)(q), s1(d0(p))], [p, q]).as_multi_linear()
    A = dl.MultiOperator([[s0, d0.pairing_adjoint() @ s1], [s1 @ d0, None]])
    xl = random_multi(Lc.domains, 10)
    assert multi_diff(Lc(xl), A(xl)) < 1e-12 * (1 + A(xl).norm("max"))
    check_multi(Lc)


def test_bilinear_jacobians():
    M = manifold(2, 8, stencil_width=3)
    V0, V1 = M.space(0, dl.Orientation.STRAIGHT), M.space(1, dl.Orientation.STRAIGHT)
    XS = M.space(1, dl.Orientation.TWISTED)
    w = dl.Wedge(V0, V1, dl.CupProduct())
    a, b = random_form(V0, 11), random_form(V1, 12)
    J = w.jacobian(a, b)
    assert J.domains.names == ("left", "right")
    v = random_multi(J.domains, 13)
    r = w(a + v[0], b + v[1]) - w(a, b) - w(v[0], v[1])
    d = J(v)[0]
    d -= r
    assert d.norm("max") < 1e-12 * (1 + r.norm("max"))
    check_multi(J)
    X = random_form(XS, 14)
    weno = dl.InteriorProduct(XS, V1, dl.ExtrusionScheme(dl.Reconstruction.WENO5))
    with pytest.raises(TypeError):
        weno.jacobian(X, b)
    Jw = weno.approximate_jacobian(X, b)
    # The X block freezes the reconstruction (approximate_jacobian_left).
    assert Jw.block(0, 0) is not None
    vb = random_form(V1, 15)
    d = Jw.block(0, 1)(vb)
    d -= weno.linearization(X, b)(vb)
    assert d.norm("max") < 1e-13 * (1 + d.norm("max"))
    check_multi(Jw)


def test_linear_and_block_operators_are_one_kind():
    M = manifold(2, 4, dl.Boundary.PERIODIC)
    V = M.space(0, dl.Orientation.STRAIGHT)
    L = dl.hodge_laplacian(V)
    # An operator on forms acts on one-component multi-forms and is its own only block.
    assert L.rows == 1 and L.cols == 1 and L.block(0, 0) is L
    assert L.domains[0].same_type_as(V)
    with pytest.raises(IndexError):
        L.block(0, 1)
    x = random_multi(L.domains, 21)
    assert np.max(np.abs(L(x)[0].vec.array - L(x[0]).vec.array)) == 0
    # A block operator is a LinearOperator; a one-by-one one acts on forms.
    one = dl.MultiOperator([[L]])
    assert isinstance(one, dl.LinearOperator)
    assert one.domain.same_type_as(V) and one.range.same_type_as(V)
    assert np.max(np.abs(one(x[0]).vec.array - L(x[0]).vec.array)) == 0
    A = mixed_laplacian(M)
    assert isinstance(A, dl.LinearOperator) and A.domain is None and A.range is None
    with pytest.raises(TypeError):
        A(x[0])
    with pytest.raises(TypeError):
        L(random_multi(A.domains, 22))
    # Mixed algebra gives block operators.
    s = one + L
    assert isinstance(s, dl.MultiOperator)
    want = L(x[0])
    want *= 2.0
    assert np.max(np.abs(s(x[0]).vec.array - want.vec.array)) < 1e-12 * (1 + want.norm("max"))
    p = L @ one
    assert isinstance(p, dl.MultiOperator)
    want = L(L(x[0]))
    assert np.max(np.abs(p(x[0]).vec.array - want.vec.array)) < 1e-12 * (1 + want.norm("max"))
    with pytest.raises(TypeError):
        A @ L
    # Blocks may be one-by-one block operators; the inverse of one is the inverse of its block.
    star = dl.HodgeStar(V)
    B = dl.MultiOperator([[dl.MultiOperator([[star]])]])
    assert np.max(np.abs(B(x[0]).vec.array - star(x[0]).vec.array)) == 0
    y = dl.inverse(B)(star(x[0]))
    assert np.max(np.abs(y.vec.array - x[0].vec.array)) < 1e-10 * (1 + x[0].norm("max"))
    with pytest.raises(TypeError):
        dl.inverse(A)
    with pytest.raises(TypeError):
        dl.MultiOperator([[A]])


def test_problems_take_either_kind_of_operator():
    M = manifold(2, 8, dl.Boundary.NONE)
    V = M.space(0, dl.Orientation.TWISTED)
    L = dl.hodge_laplacian(V) + dl.identity(V)
    f = random_form(V, 23)

    def solve(problem, x):
        solver = dl.LinearSolver(rtol=1e-12)
        solver.problem = problem
        solver.solve(x)

    u, w, v = V.zeros(), V.zeros(), dl.MultiFormSpace([V]).zeros()
    solve(dl.LinearProblem(L, f), u)
    # A one-by-one block operator with a form right-hand side, and its preconditioner.
    problem = dl.LinearProblem(dl.MultiOperator([[L]]), f)
    problem.set_preconditioner(dl.MultiOperator([[L]]))
    solve(problem, w)
    assert np.max(np.abs(u.vec.array - w.vec.array)) < 1e-9 * (1 + u.norm("max"))
    # An operator on forms with a multi-form right-hand side.
    b = dl.MultiFormSpace([V]).zeros()
    b[0] = f
    solve(dl.LinearProblem(L, b), v)
    assert np.max(np.abs(u.vec.array - v[0].vec.array)) < 1e-9 * (1 + u.norm("max"))
    # A block system needs a multi-form right-hand side.
    A = mixed_laplacian(M)
    with pytest.raises(TypeError):
        dl.LinearProblem(A, f)
