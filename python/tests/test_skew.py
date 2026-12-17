"""SkewLieDerivative (the energy-conserving split form of the centered Lie derivative) and frozen_apply from Python."""

import math

import numpy as np
import pytest

import declib as dl

from test_contract import manifold, random_form

VEL = (0.7, -0.45, 0.35)


def open_box(n, N):
    topo = dl.StagTopology((N,) * n, boundary=dl.Boundary.NONE, stencil_width=3)
    return dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo), dl.GridMapping.straight_on_primal())


def flux(M, velocity, exterior):
    n = M.dimension
    XS = M.space(n - 1, dl.Orientation.TWISTED)
    kind = dl.FieldKind.N_MINUS_ONE_FORM

    def U(*x):
        return velocity(*x)[:n]

    X = XS.from_vector_field(U, kind) if n > 1 else XS.from_function(lambda *x: U(*x)[0])
    if exterior:
        if n > 1:
            X.set_exterior_values(U, kind=kind)
        else:
            X.set_exterior_values(lambda *x: U(*x)[0])
    return X


def constant(*x):
    return VEL


def rotation(*x):
    if len(x) == 1:
        return (0.6,)
    v = (-(x[1] - 0.5), x[0] - 0.5)
    return v + ((0.3,) if len(x) == 3 else ())


def abs_mass(V):
    m = dl.mass(V)(ones(V))
    out = V.zeros()
    out.vec.setArray(np.abs(m.vec.getArray()))
    return out


def ones(V):
    f = V.zeros()
    f.vec.set(1.0)
    return f


def energy_product(m, a, b):
    """sum_i |M_ii| a_i b_i over all ranks."""
    t = a.vec.copy()
    t.pointwiseMult(t, m.vec)
    return t.dot(b.vec)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_periodic_is_the_split_of_the_centered_lie_derivative(n):
    M = manifold(n, 4 if n == 3 else 8, stencil_width=2)
    X = random_form(M.space(n - 1, dl.Orientation.TWISTED), 1)
    for k in range(n + 1):
        V = M.space(k, dl.Orientation.STRAIGHT)
        S = dl.SkewLieDerivative(X, V)
        assert not S.bounded
        assert S.inflow == dl.SkewInflow.SAT
        A = dl.lie_derivative(X, V, dl.ExtrusionScheme(dl.Reconstruction.CENTERED))
        Mk = dl.mass(V)
        a = random_form(V, 2)
        want = A(a)
        want -= dl.inverse(Mk)(A.pairing_adjoint()(Mk(a)))
        want.vec.scale(0.5)
        got = S(a)
        got -= want
        assert got.norm("max") < 1e-11 * (1 + want.norm("max"))
        assert S.boundary_energy_rate(a) == 0
        # Affine: the Jacobian is the linear part, and the operator is an Expr node.
        e = dl.Expr.argument(V, "a")
        G = dl.ComposedOperator(S(e), [e])
        d = G(a)
        d -= S.linear(a)
        assert d.norm("max") < 1e-12 * (1 + want.norm("max"))


@pytest.mark.parametrize("n", [1, 2, 3])
def test_boundary_form_is_the_flux_through_the_boundary(n):
    N = 6 if n == 3 else 12
    h = 1.0 / N
    M = open_box(n, N)
    V = M.space(0, dl.Orientation.STRAIGHT)
    S = dl.SkewLieDerivative(flux(M, constant, True), V)
    assert S.bounded
    B = S.boundary_form()
    assert B.vec.sum() == pytest.approx(0, abs=1e-12)
    cmax = max(abs(c) for c in VEL[:n])
    assert B.vec.min()[1] == pytest.approx(-cmax * h ** (n - 1), abs=1e-12)
    assert B.vec.max()[1] == pytest.approx(cmax * h ** (n - 1), abs=1e-12)
    inflow = S.inflow_cells()
    assert inflow.vec.dot(B.vec) < 0


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("velocity", [constant, rotation])
@pytest.mark.parametrize("inflow", [dl.SkewInflow.SAT, dl.SkewInflow.STRONG])
def test_energy_changes_by_the_boundary_terms(n, velocity, inflow):
    M = open_box(n, 12)
    V = M.space(0, dl.Orientation.STRAIGHT)
    S = dl.SkewLieDerivative(flux(M, velocity, True), V, inflow=inflow)
    m = abs_mass(V)
    a = random_form(V, 3)
    a.set_exterior_values(lambda *x: 1.0 + 0.5 * math.sin(3 * x[0]))
    if inflow == dl.SkewInflow.STRONG:
        S.impose_inflow(a)  # the inflow cells take the data
        # Imposing twice changes nothing.
        b = a.copy()
        S.impose_inflow(b)
        b -= a
        assert b.norm("max") == 0
    rate = -energy_product(m, a, S(a))
    if inflow == dl.SkewInflow.SAT:
        assert rate == pytest.approx(S.boundary_energy_rate(a), abs=1e-11)
    else:
        # The inflow cells hold the data and get no tendency: the rate counts only the other cells.
        L = S(a)
        assert energy_product(S.inflow_cells(), L, L) == 0


def test_strong_inflow_as_a_node():
    M = open_box(2, 12)
    V = M.space(0, dl.Orientation.STRAIGHT)
    S = dl.SkewLieDerivative(flux(M, constant, True), V, inflow=dl.SkewInflow.STRONG)
    a = random_form(V, 4)
    a.set_exterior_values(lambda *x: 2.0 + x[1])
    e = dl.Expr.argument(V, "a")
    G = dl.ComposedOperator(S.impose_inflow(e), [e])
    got = G(a)
    S.impose_inflow(a)
    got -= a
    assert got.norm("max") < 1e-14
    assert dl.impose_inflow(S, e).space is V


@pytest.mark.parametrize("n", [2, 3])
def test_frozen_apply(n):
    # T(X, a) w = the derivative in X of L_X a at (X, a), held by reference: the node follows its
    # coefficients and the forms written outside the graph.
    M = manifold(n, 6, stencil_width=3)
    XS, V = M.space(n - 1, dl.Orientation.TWISTED), M.space(n, dl.Orientation.STRAIGHT)
    weno = dl.ExtrusionScheme(dl.Reconstruction.WENO5)
    Xh, ah = XS.zeros(), V.zeros()
    T = dl.LieDerivative(Xh, V, weno).vector_field_jacobian(ah)
    X, a, w = dl.Expr.argument(XS, "X"), dl.Expr.argument(V, "a"), dl.Expr.argument(XS, "w")
    y = dl.frozen_apply(T, [(Xh, X), (ah, a)], w, "transport")
    G = dl.ComposedOperator(y, [X, a, w])
    X0, a0, w0 = random_form(XS, 1), random_form(V, 2), random_form(XS, 3)

    def direct(Xv, av):
        return dl.LieDerivative(Xv, V, weno).vector_field_jacobian(av)(w0)

    out = G(X0, a0, w0)
    out -= direct(X0, a0)
    assert out.norm("max") < 1e-13
    X1 = random_form(XS, 4)
    out1 = G(X1, a0, w0)
    d = out1.copy()
    d -= direct(X1, a0)
    assert d.norm("max") < 1e-13
    Xh.vec.set(0.0)  # a held form written outside the graph is copied again before the next use
    out2 = G(X1, a0, w0)
    out2 -= out1
    assert out2.norm("max") == 0
    # Linear in w. The node lowers to the transport node of the coefficients, whose derivative in X is
    # approximate here: WENO5 scales its epsilon by a domain mean (see test_lie_lowering.py).
    assert dl.derivative_quality(y, [w]) == dl.DerivativeQuality.EXACT
    assert dl.derivative_quality(y, [X]) != dl.DerivativeQuality.EXACT
    with pytest.raises(TypeError):
        dl.frozen_apply(T, [(Xh, a), (ah, a)], w)
    # The linearization of an interior product lowers to the frozen extrusion node: the same values.
    ip = dl.InteriorProduct(XS, V, weno)
    Lh = ip.linearization(Xh, ah)
    b = dl.Expr.argument(V, "b")
    H = dl.ComposedOperator(dl.frozen_apply(Lh, [(Xh, X), (ah, a)], b), [X, a, b])
    b0 = random_form(V, 5)
    got = H(X0, a0, b0)
    got -= ip.linearization(X0, a0)(b0)
    assert got.norm("max") < 1e-12
