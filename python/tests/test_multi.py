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
    x, w = random_multi(A.domain, 1), random_multi(A.range, 2)
    y = A(x)
    z = A.domain.zeros()
    A.apply_transpose(w, z)
    scale = 1 + y.norm() * w.norm() + x.norm() * z.norm()
    assert abs(y.dot(w) - x.dot(z)) < tol * scale
    for M in (A.shell(), A.assemble(), A.assemble("aijkokkos")):
        ym = A.range.zeros()
        M.mult(x.vec, ym.vec)
        assert multi_diff(ym, y) < tol * (1 + y.norm("max"))
    for mat_type in ("nest", "aijkokkos"):
        T = A.assemble_transpose(mat_type)
        zt = A.domain.zeros()
        T.mult(w.vec, zt.vec)
        assert multi_diff(zt, z) < tol * (1 + z.norm("max"))
        R = A.assemble(mat_type)
        A.assemble_into(R)
        yr = A.range.zeros()
        R.mult(x.vec, yr.vec)
        assert multi_diff(yr, y) < tol * (1 + y.norm("max"))
    beta = random_multi(A.range.dual_space(), 3)
    ad = A.pairing_adjoint()(beta)
    lhs = sum(dl.TopologicalPairing(A.range[i])(y[i], beta[i]) for i in range(A.rows))
    rhs = sum(dl.TopologicalPairing(A.domain[j])(x[j], ad[j]) for j in range(A.cols))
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
    x = random_multi(A.domain, 5)
    s = (A + 2.0 * A - A)(x)
    want = A(x).scale(2.0)
    assert multi_diff(s, want) < 1e-12 * (1 + want.norm("max"))
    I = dl.identity(A.domain)
    assert I.is_identity and multi_diff(I(x), x) == 0
    D = dl.block_diag([dl.HodgeStar(A.domain[0]), dl.HodgeStar(A.domain[1])])
    assert D.is_diagonal and not D.is_identity
    check_multi(D)


def test_essential_conditions_on_a_mixed_system():
    M = manifold(2, 5, dl.Boundary.NONE)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    Vc = V0.with_essential([dl.EssentialCondition(dl.BoundaryRegion.all(), lambda x, y: 1.0 + x * y)])
    L = dl.hodge_laplacian(Vc)
    A = dl.block_diag([L, dl.HodgeStar(M.space(2, dl.Orientation.STRAIGHT))])
    W = A.domain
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
    xl = random_multi(Lc.domain, 10)
    assert multi_diff(Lc(xl), A(xl)) < 1e-12 * (1 + A(xl).norm("max"))
    check_multi(Lc)


def test_bilinear_jacobians():
    M = manifold(2, 8, stencil_width=3)
    V0, V1 = M.space(0, dl.Orientation.STRAIGHT), M.space(1, dl.Orientation.STRAIGHT)
    XS = M.space(1, dl.Orientation.TWISTED)
    w = dl.Wedge(V0, V1, dl.CupProduct())
    a, b = random_form(V0, 11), random_form(V1, 12)
    J = w.jacobian(a, b)
    assert J.domain.names == ("left", "right")
    v = random_multi(J.domain, 13)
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
