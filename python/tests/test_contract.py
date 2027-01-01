"""The operator capability contract from Python: action, adjoint action,
assembly, adjoint assembly, Jacobian and Jacobian adjoint."""

import math

import numpy as np
import pytest

import declib as dl

MAPPINGS = [dl.GridMapping.straight_on_primal(), dl.GridMapping.twisted_on_primal()]


def manifold(n, N, boundary=dl.Boundary.PERIODIC, mapping=None, stencil_width=1):
    topo = dl.StagTopology((N,) * n, boundary=boundary, stencil_width=stencil_width)
    return dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo), mapping)


def random_form(space, seed=0):
    f = space.zeros()
    f.vec.setArray(np.random.default_rng(seed).uniform(-1, 1, space.local_size))
    return f


def check_linear(A, tol=1e-11):
    """Every entry of the contract for a linear operator."""
    x, w = random_form(A.domain, 1), random_form(A.range, 2)
    y = A(x)
    z = A.domain.zeros()
    A.apply_transpose(w, z)
    scale = 1 + y.vec.norm() * w.vec.norm() + x.vec.norm() * z.vec.norm()
    assert abs(y.vec.dot(w.vec) - x.vec.dot(z.vec)) < tol * scale

    M = A.assemble()
    ya = A.range.zeros()
    M.mult(x.vec, ya.vec)
    ya -= y
    assert ya.norm("max") < tol * (1 + y.norm("max"))

    T = A.assemble_transpose()
    zt = A.domain.zeros()
    T.mult(w.vec, zt.vec)
    zt -= z
    assert zt.norm("max") < tol * (1 + z.norm("max"))

    R = A.assemble()
    R.scale(3.0)
    A.assemble_into(R)
    R.axpy(-1.0, M)
    assert R.norm() < tol * (1 + M.norm())

    beta = random_form(A.range.dual_space(), 3)
    ad = A.pairing_adjoint()(beta)
    lhs = dl.TopologicalPairing(A.range)(y, beta)
    rhs = dl.TopologicalPairing(A.domain)(x, ad)
    assert abs(lhs - rhs) < tol * (1 + abs(lhs))


@pytest.mark.parametrize("mapping", MAPPINGS)
@pytest.mark.parametrize("n", [1, 2, 3])
def test_linear_operators(n, mapping):
    M = manifold(n, 4, boundary=dl.Boundary.GHOSTED, mapping=mapping)
    for k in range(n + 1):
        V = M.space(k, dl.Orientation.STRAIGHT)
        if k < n:
            check_linear(dl.ExteriorDerivative(V))
        check_linear(dl.HodgeStar(V))
        check_linear(dl.hodge_laplacian(V))
        check_linear(dl.ExteriorDerivative(V).T if k < n else dl.identity(V))


@pytest.mark.parametrize("n", [1, 2, 3])
def test_frozen_products(n):
    M = manifold(n, 12 if n == 1 else 6, stencil_width=3)
    X = random_form(M.space(n - 1, dl.Orientation.TWISTED), 4)
    for k in range(1, n + 1):
        V = M.space(k, dl.Orientation.STRAIGHT)
        a = random_form(V, 5)
        ip = dl.InteriorProduct(X.space, V, dl.ExtrusionScheme())
        check_linear(ip.fix_left(X))
        check_linear(ip.fix_right(a))
        weno = dl.InteriorProduct(X.space, V, dl.ExtrusionScheme(dl.Reconstruction.WENO5))
        check_linear(weno.linearization(X, a))
    for k in range(n + 1):
        for l in range(n + 1 - k):
            Vk, Vl = M.space(k, dl.Orientation.STRAIGHT), M.space(l, dl.Orientation.STRAIGHT)
            w = dl.Wedge(Vk, Vl, dl.CupProduct())
            check_linear(w.fix_left(random_form(Vk, 6)))
            check_linear(w.fix_right(random_form(Vl, 7)))
            Tl = M.space(l, dl.Orientation.TWISTED)
            for left, right in ((Vk, Tl), (Tl, Vk)):
                w = dl.Wedge(left, right, dl.AdjointCup())
                check_linear(w.fix_left(random_form(left, 8)))
                check_linear(w.fix_right(random_form(right, 9)))
            Tk = M.space(k, dl.Orientation.TWISTED)
            w = dl.Wedge(Tk, Tl, dl.WhitneyCup())
            check_linear(w.fix_left(random_form(Tk, 10)))
            check_linear(w.fix_right(random_form(Tl, 11)))


@pytest.mark.parametrize("scheme", [dl.HodgeScheme.DIAGONAL, dl.HodgeOptions.metric_averaged(),
                                    dl.HodgeOptions.collocation(4), dl.HodgeOptions.galerkin()])
def test_weighted_mass(scheme):
    M = manifold(2, 10, boundary=dl.Boundary.GHOSTED, stencil_width=3)
    for k in range(3):
        V = M.space(k, dl.Orientation.STRAIGHT)
        W = dl.WeightedMass(V, scheme)
        w, a = random_form(W.left, 1), random_form(V, 2)
        check_linear(W.fix_left(w))
        check_linear(W.fix_right(a))
        # The density a^T M_v a: nonnegative, and the transpose in the weight.
        rho = dl.transpose_left(W)(a, a)
        assert rho.vec.min()[1] >= -1e-14 * rho.vec.norm()
        assert abs(rho.vec.dot(w.vec) - W(w, a).vec.dot(a.vec)) < 1e-12 * rho.vec.norm() * w.vec.norm()


@pytest.mark.parametrize("mapping", MAPPINGS)
@pytest.mark.parametrize("boundary", [dl.Boundary.PERIODIC, dl.Boundary.GHOSTED])
def test_trisk_operators(mapping, boundary):
    M = manifold(2, 6, boundary=boundary, mapping=mapping)
    S1, T1, T2 = (M.space(1, dl.Orientation.STRAIGHT), M.space(1, dl.Orientation.TWISTED),
                  M.space(2, dl.Orientation.TWISTED))
    for w in dl.TriskWeights:
        check_linear(dl.TriskR(T2, w))
        check_linear(dl.TriskW(T1, w))
        if boundary == dl.Boundary.GHOSTED:
            check_linear(dl.TriskW(T1, w, open=[dl.BoundaryRegion.all()]))
            q = random_form(M.space(0, dl.Orientation.TWISTED), 7)
            check_linear(dl.TriskQ(T1, weights=w, open=[dl.BoundaryRegion.all()]).fix_left(q))
    if mapping == dl.GridMapping.straight_on_primal():
        check_linear(dl.TriskHalfCellFlux(T2))
        P = dl.TriskHalfCellFlux.correction(T1)
        check_linear(P)
        # P^+ W P does no work.
        F = random_form(T1, 8)
        y = P.pairing_adjoint()(dl.TriskW(T1)(P(F)))
        assert abs(dl.TopologicalPairing(S1)(y, F)) < 1e-12
    else:
        with pytest.raises(TypeError):
            dl.TriskHalfCellFlux(T2)
    u, y, h = random_form(S1, 4), random_form(T1, 5), random_form(T2, 6)
    terms = [(0.5, None), (0.25, dl.TriskW(T1) @ dl.HodgeStar(S1))]
    for p in dl.PhiScheme:
        if p not in (dl.PhiScheme.HOLLINGSWORTH, dl.PhiScheme.CUSTOM):
            Phi = dl.TriskPhi(S1, p)
            check_linear(Phi.fix_left(u))
            check_linear(Phi.fix_right(y))
        t = terms if p == dl.PhiScheme.CUSTOM else None
        F = dl.MassFlux(S1, p, terms=t)
        check_linear(F.fix_left(h))
        check_linear(F.fix_right(u))
        K = dl.KineticEnergy(S1, p, terms=t)
        check_linear(K.jacobian(u))
    topo = dl.StagTopology((8, 8), boundary=boundary, stencil_width=3)
    M3 = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo), mapping)
    T1q, T0q, S1q = (M3.space(1, dl.Orientation.TWISTED), M3.space(0, dl.Orientation.TWISTED),
                     M3.space(1, dl.Orientation.STRAIGHT))
    vel, q, Fq = random_form(S1q, 7), random_form(T0q, 8), random_form(T1q, 9)
    for edge in dl.QEdgeReconstruction:
        Q = dl.TriskQ(T1q, edge=edge, velocity=vel)
        check_linear(Q.fix_left(q))
        check_linear(Q.linearization(q, Fq))
        if edge == dl.QEdgeReconstruction.APVM:
            check_linear(Q.velocity_derivative(q, Fq))
    T2q = M3.space(2, dl.Orientation.TWISTED)
    hq = dl.trisk_cell_measures(T2q)
    hq.vec.scale(1.5)
    for rec in dl.DepthReconstruction:
        r = dl.MassFluxRatio(hq, Fq, rec)
        check_linear(r)
        check_linear(r.pairing_adjoint())
        check_linear(r.mass_derivative(Fq))


def test_is_identity():
    V = manifold(2, 4).space(1, dl.Orientation.STRAIGHT)
    I = dl.identity(V)
    assert I.is_identity and (I @ I).is_identity and (1.0 * I).is_identity
    assert not (2.0 * I).is_identity
    assert not dl.HodgeStar(V).is_identity


@pytest.mark.parametrize("reconstruction", [dl.Reconstruction.CENTERED, dl.Reconstruction.WENO5])
def test_lie_derivative_jacobian_products(reconstruction):
    M = manifold(2, 6, stencil_width=3)
    X = random_form(M.space(1, dl.Orientation.TWISTED), 8)
    V = M.space(1, dl.Orientation.STRAIGHT)
    L = dl.LieDerivative(X, V, dl.ExtrusionScheme(reconstruction))
    assert L.has_exact_jacobian
    a, v, w = random_form(V, 9), random_form(V, 10), random_form(V, 11)
    J = L.jacobian(a)
    jv, jv2 = J(v), V.zeros()
    L.apply_jacobian(a, v, jv2)
    jv2 -= jv
    assert jv2.norm("max") < 1e-12 * (1 + jv.norm("max"))
    jt = V.zeros()
    L.apply_jacobian_transpose(a, w, jt)
    assert abs(jv.vec.dot(w.vec) - v.vec.dot(jt.vec)) < 1e-11 * (1 + jv.vec.norm() * w.vec.norm())
    check_linear(L.approximate_jacobian(a))


def test_python_nonlinear_operator_defaults():
    """A Python subclass gets the Jacobian products from its jacobian()."""
    V = manifold(1, 8).space(0, dl.Orientation.STRAIGHT)

    class Square(dl.NonlinearOperator):
        def __init__(self):
            self.domain = self.range = V

        def apply(self, x, y):
            y.vec.pointwiseMult(x.vec, x.vec)

        def jacobian(self, x):
            return _Diag(x)

    class _Diag(dl.LinearOperator):
        def __init__(self, x):
            self.domain = self.range = V
            self._x = x

        def apply(self, v, y):
            y.vec.pointwiseMult(self._x.vec, v.vec)
            y.vec.scale(2.0)

        def apply_transpose(self, w, z):
            self.apply(w, z)

    F = Square()
    assert F.has_exact_jacobian
    x, v = random_form(V, 12), random_form(V, 13)
    y = V.zeros()
    F.apply_jacobian(x, v, y)
    expected = 2 * x.vec.getArray() * v.vec.getArray()
    assert np.allclose(y.vec.getArray(), expected)
    z = V.zeros()
    F.apply_jacobian_transpose(x, v, z)
    assert np.allclose(z.vec.getArray(), expected)


def test_copy_boundary_values_from():
    M = manifold(2, 4, boundary=dl.Boundary.GHOSTED)
    V = M.space(0, dl.Orientation.TWISTED)
    src = random_form(V, 14)
    src.set_boundary_values(dl.BoundaryRegion.all(), lambda x, y: 1 + x + math.sin(y))
    dst = random_form(V, 15)
    before = dst.copy()
    dst.copy_boundary_values_from(src)
    assert dst.has_boundary_values
    before -= dst
    assert before.norm("max") == 0
    gap = dst.boundary_values()
    gap -= src.boundary_values()
    assert gap.norm("max") == 0
    with pytest.raises(TypeError):
        dst.copy_boundary_values_from(M.space(0, dl.Orientation.STRAIGHT).zeros())


@pytest.mark.parametrize("n", [1, 2, 3])
def test_pointwise_operators(n):
    M = manifold(n, 4)
    for k in (0, n):
        V = M.space(k, dl.Orientation.STRAIGHT)
        m = dl.pointwise.cell_measures(V)
        x = random_form(V, 4)
        x.vec.scale(0.25)
        x.vec.shift(1.0)
        x.vec.pointwiseMult(x.vec, m.vec)  # densities in [0.75, 1.25]
        F = dl.PointwiseMap(V, "log")
        check_linear(F.jacobian(x))
        G = dl.PointwiseBinaryMap(V, "divide")
        y = dl.pointwise.exp(x)
        check_linear(G.jacobian(0, x, y))
        check_linear(G.jacobian(1, x, y))
        check_linear(dl.diagonal(y))


@pytest.mark.parametrize("fiber", ["gradient", "adjoint"])
def test_lie_derivative_vector_field_jacobian(fiber):
    """The derivative in the vector field gives L_X m when applied to X, and keeps the linear contract."""
    M = manifold(2, 8, stencil_width=4)
    V = M.space(2, dl.Orientation.TWISTED, dl.Bundle.cotangent(2, dl.Orientation.STRAIGHT))
    u = random_form(V.dual_space(), 12)
    m = random_form(V, 13)
    L = dl.LieDerivative(u, V, dl.ExtrusionScheme(dl.Reconstruction.WENO3), fiber=fiber)
    J = L.vector_field_jacobian(m)
    want = V.zeros()
    L.apply(m, want)
    got = J(u)
    got -= want
    assert got.norm("max") < 1e-12 * (1 + want.norm("max"))
    check_linear(J)
