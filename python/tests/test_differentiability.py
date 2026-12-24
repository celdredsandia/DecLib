"""Differentiability from Python: derivative qualities, the piecewise kind, derivative operators and the checks."""

import numpy as np
import pytest

import declib as dl
from declib import pointwise as pw

from test_composed import positive_form
from test_contract import check_linear, manifold, random_form

Q = dl.DerivativeQuality


def fixed(order=5, **kw):
    return dl.ReconstructionOptions(order, dl.WenoWeights.JIANG_SHU, epsilon_scale=dl.EpsilonScale.FIXED,
                                    fixed_epsilon=1e-6, **kw)


def smooth_form(space, seed):
    f = space.zeros()
    n = space.local_size
    t = np.linspace(0, 1, n, endpoint=False)
    noise = np.random.default_rng(seed).uniform(-1, 1, n)
    f.vec.setArray(1 + 0.6 * np.sin(2 * np.pi * t) + 0.05 * noise)
    return f



def test_domain_mean_epsilon_chain_rule():
    # The WENO5 preset scales its epsilon by the domain mean of the density; on n-forms the derivatives carry
    # its chain rule: the Jacobian in the form passes a Taylor test (with the epsilon held fixed the remainders
    # would only fall linearly), the second derivatives through the graph pass check_second_derivative.
    M = manifold(2, 8, stencil_width=3)
    XS, V = M.space(1, dl.Orientation.TWISTED), M.space(2, dl.Orientation.TWISTED)
    X, a, v = positive_form(XS, 1), smooth_form(V, 2), random_form(V, 3)
    ip = dl.InteriorProduct(XS, V, dl.ExtrusionScheme(dl.Reconstruction.WENO5))
    assert ip.differentiability(1) == Q.EXACT and ip.has_exact_jacobian_right
    J = ip.derivative_in_form(X, a)
    check_linear(J)
    f0, jv = ip(X, a), J(v)
    r = []
    for h in (1e-3, 5e-4, 2.5e-4, 1.25e-4):
        p = a.copy()
        p.axpy(h, v)
        d = ip(X, p)
        d.axpy(-1, f0)
        d.axpy(-h, jv)
        r.append(d.norm("max"))
    assert all(r[i] / r[i + 1] > 3.5 for i in range(len(r) - 1)), r
    e = dl.Expr.argument(V, "a")
    G = dl.ComposedOperator(ip(dl.Expr.parameter(X), e), [e])
    assert G.derivative_quality(2) == Q.EXACT
    w = random_form(G.range, 4)
    assert dl.check_adjoint(G, a, v, w) < 1e-12
    rem, sym = dl.check_second_derivative(G, a, v, random_form(V, 5), w, h0=1e-3)
    assert all(rem[i] / rem[i + 1] > 3.5 or rem[i + 1] < 1e-12 for i in range(len(rem) - 1)), rem
    assert sym < 1e-10

def test_qualities_of_graphs():
    V0 = manifold(2, 6).space(0, dl.Orientation.STRAIGHT)
    f, g = dl.Expr.argument(V0, "f"), dl.Expr.argument(V0, "g")
    smooth = dl.ComposedOperator(pw.exp(f * g) + pw.log(f), [f, g])
    assert smooth.derivative_quality() == Q.EXACT
    assert smooth.derivative_quality(2) == Q.EXACT
    kinks = dl.ComposedOperator(pw.abs(f) + pw.max(f, g), [f, g])
    assert kinks.has_exact_jacobian
    assert kinks.derivative_quality() == Q.PIECEWISE
    assert dl.derivative_quality(pw.abs(f) + g, [g]) == Q.EXACT
    assert dl.derivative_quality([pw.abs(f) + g], [f]) == Q.PIECEWISE
    assert dl.PointwiseMap(V0, "abs").differentiability(1) == Q.PIECEWISE
    assert dl.PointwiseMap(V0, "exp").differentiability(2) == Q.EXACT
    F = dl.ComposedFunctional(dl.max_of(f) + dl.inner(f, f), [f])
    assert F.derivative_quality() == Q.PIECEWISE


def test_interior_products_and_lie_derivatives():
    M = manifold(2, 8, stencil_width=3)
    XS, V = M.space(1, dl.Orientation.TWISTED), M.space(2, dl.Orientation.TWISTED)
    X = random_form(XS, 1)
    a, v = smooth_form(V, 2), random_form(V, 3)
    up = dl.InteriorProduct(XS, V, dl.ExtrusionScheme(dl.Reconstruction.UPWIND))
    assert up.differentiability(0) == Q.PIECEWISE
    assert up.differentiability(1) == Q.EXACT
    assert up.has_piecewise_jacobian_left
    check_linear(up.piecewise_jacobian_left(X, a))
    # The domain-mean epsilon of the presets: exact through its chain rule on n-forms, held fixed (approximate)
    # on forms of lower degree, whose outputs read several.
    assert dl.InteriorProduct(XS, V, dl.ExtrusionScheme(dl.Reconstruction.WENO5)).differentiability(1) == Q.EXACT
    V1 = M.space(1, dl.Orientation.STRAIGHT)
    assert dl.InteriorProduct(XS, V1, dl.ExtrusionScheme(dl.Reconstruction.WENO5)).differentiability(1) == Q.APPROXIMATE
    teno = dl.ExtrusionScheme(dl.Reconstruction.TENO, recon=fixed(5))
    ip = dl.InteriorProduct(XS, V, teno)
    assert ip.differentiability(1) == Q.PIECEWISE
    J = ip.piecewise_jacobian_right(X, a)
    check_linear(J)
    # Taylor test away from the switches.
    f0, jv = ip(X, a), J(v)
    r = []
    for h in (1e-7, 5e-8, 2.5e-8):
        p = a.copy()
        p.axpy(h, v)
        d = ip(X, p)
        d.axpy(-1, f0)
        d.axpy(-h, jv)
        r.append(d.norm("max"))
    assert max(r) < 1e-9
    # As a node: Exact refuses it, Piecewise takes the active branch.
    e = dl.Expr.argument(V, "a")
    G = dl.ComposedOperator(ip(dl.Expr.parameter(X), e), [e])
    assert G.derivative_quality() == Q.PIECEWISE
    with pytest.raises(TypeError):
        G.jacobian(a)
    y = G.range.zeros()
    G.apply_jacobian(a, v, y, kind=dl.Linearization.PIECEWISE)
    d = y.copy()
    d -= jv
    assert d.norm("max") < 1e-12 * (1 + jv.norm("max"))
    assert dl.check_adjoint(G, a, v, random_form(G.range, 4), kind=dl.Linearization.PIECEWISE) < 1e-12
    # The Lie derivative.
    L = dl.LieDerivative(X, V, teno)
    assert not L.has_exact_jacobian
    assert L.has_piecewise_jacobian
    assert L.differentiability() == Q.PIECEWISE
    check_linear(L.piecewise_jacobian(a))


def test_frozen_extrusion():
    M = manifold(2, 8, stencil_width=3)
    XS, V = M.space(1, dl.Orientation.TWISTED), M.space(2, dl.Orientation.TWISTED)
    X, w = random_form(XS, 1), random_form(XS, 5)
    a, b, v = smooth_form(V, 2), random_form(V, 6), random_form(V, 3)
    ip = dl.InteriorProduct(XS, V, dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=fixed(5)))
    pX, pw_, pa, pb = (dl.Expr.parameter(f) for f in (X, w, a, b))
    e = dl.Expr.argument(V, "alpha")
    # E(X, alpha; X, alpha) = i_X alpha, with the derivative in the form through both inputs.
    G = dl.ComposedOperator(ip.frozen_extrusion(pX, e, pX, e), [e])
    y = G.range.zeros()
    G.apply(a, y)
    d = y.copy()
    d -= ip(X, a)
    assert d.norm("max") < 1e-13 * (1 + y.norm("max"))
    assert G.derivative_quality() == Q.EXACT
    G.apply_jacobian(a, v, y)
    d = y.copy()
    d -= ip.derivative_in_form(X, a)(v)
    assert d.norm("max") < 1e-12 * (1 + y.norm("max"))
    assert dl.check_adjoint(G, a, v, random_form(G.range, 4)) < 1e-12
    # The two transposes pair with the value.
    c = random_form(ip.range, 7)
    py = dl.Expr.parameter(c)
    parts = [dl.ComposedOperator(ip.frozen_extrusion(pX, e, *ab, part=part), [e])
             for ab, part in (((pw_, pb), "value"), ((pb, py), "transpose_in_velocity"),
                              ((pw_, py), "transpose_in_form"))]
    out = []
    for H in parts:
        z = H.range.zeros()
        H.apply(a, z)
        out.append(z)
    e0 = out[0].vec.dot(c.vec)
    assert abs(out[1].vec.dot(w.vec) - e0) < 1e-12 * (1 + abs(e0))
    assert abs(out[2].vec.dot(b.vec) - e0) < 1e-12 * (1 + abs(e0))
    with pytest.raises(TypeError):
        ip.frozen_extrusion(pX, e, pX, e, part="other")


def test_smooth_switch_velocity_derivative():
    # A smooth upwind switch: the derivative in the vector field is exact (the switch at every target of the
    # product correction), and the frozen extrusion node has the derivative in its side.
    M = manifold(2, 8, stencil_width=3)
    XS, V = M.space(1, dl.Orientation.TWISTED), M.space(2, dl.Orientation.TWISTED)
    ip = dl.InteriorProduct(XS, V, dl.ExtrusionScheme(dl.Reconstruction.UPWIND, velocity_order=4,
                                                      upwind_switch=dl.UpwindSwitch.TANH, switch_width=0.5))
    assert ip.has_exact_jacobian_left
    assert ip.differentiability(0) == Q.EXACT
    X, a, v = random_form(XS, 1), smooth_form(V, 2), random_form(XS, 3)
    X.vec.scale(0.3)
    J = ip.piecewise_jacobian_left(X, a)
    jv = J(v)
    rem = []
    for h in (1e-3, 2.5e-4, 6.25e-5):
        p = X.copy()
        p.vec.axpy(h, v.vec)
        d = ip(p, a)
        d -= ip(X, a)
        d.vec.axpy(-h, jv.vec)
        rem.append(d.norm("max"))
    assert rem[1] < rem[0] / 12 and rem[2] < rem[1] / 12
    check_linear(J)
    s, e = dl.Expr.argument(XS, "s"), dl.Expr.argument(V, "alpha")
    G = dl.ComposedOperator(ip.frozen_extrusion(s, e, s, e), [s, e])
    assert G.derivative_quality() == Q.EXACT


def test_face_bound_derivatives():
    # A face bound on pencils: the derivatives of its active branch in both arguments (the clip of the product
    # correction reads the velocity), and the frozen extrusion node with the derivative in its side.
    M = manifold(2, 8, stencil_width=3)
    XS, V = M.space(1, dl.Orientation.TWISTED), M.space(2, dl.Orientation.TWISTED)
    recon = dl.ReconstructionOptions(5, dl.WenoWeights.JIANG_SHU, epsilon_scale=dl.EpsilonScale.FIXED,
                                     fixed_epsilon=1e-2)
    ip = dl.InteriorProduct(XS, V, dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=recon, velocity_order=4,
                                                      bound=dl.FaceBound.POSITIVE))
    assert not ip.has_exact_jacobian_left and ip.has_piecewise_jacobian_left
    assert ip.differentiability(0) == Q.PIECEWISE and ip.differentiability(1) == Q.PIECEWISE
    X, a = positive_form(XS, 1), smooth_form(V, 2)
    check_linear(ip.piecewise_jacobian_left(X, a))
    check_linear(ip.piecewise_jacobian_right(X, a))
    s, e = dl.Expr.argument(XS, "s"), dl.Expr.argument(V, "alpha")
    G = dl.ComposedOperator(ip.frozen_extrusion(s, e, s, e), [s, e])
    assert G.derivative_quality() == Q.PIECEWISE


def test_mixing_ratio_derivatives():
    # A mixing ratio on pencils: the derivatives of its active branch in both arguments, and the node with the
    # carrier as an input of the graph (with_carrier), differentiable in it too.
    M = manifold(2, 8, stencil_width=3)
    XS, V = M.space(1, dl.Orientation.TWISTED), M.space(2, dl.Orientation.TWISTED)
    recon = dl.ReconstructionOptions(5, dl.WenoWeights.JIANG_SHU, epsilon_scale=dl.EpsilonScale.FIXED,
                                     fixed_epsilon=1e-2)
    rho = positive_form(V, 5)
    ip = dl.InteriorProduct(XS, V, dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=recon, velocity_order=4,
                                                      bound=dl.FaceBound.POSITIVE),
                            carrier=rho, lower=0.0, upper=10.0)
    assert ip.has_piecewise_jacobian_left and ip.has_piecewise_jacobian_right
    assert ip.differentiability(0) == Q.PIECEWISE and ip.differentiability(1) == Q.PIECEWISE
    X, a = positive_form(XS, 1), positive_form(V, 2)
    check_linear(ip.piecewise_jacobian_left(X, a))
    check_linear(ip.piecewise_jacobian_right(X, a))
    eX, ea, er = dl.Expr.argument(XS, "X"), dl.Expr.argument(V, "alpha"), dl.Expr.argument(V, "rho")
    G = dl.ComposedOperator(ip.with_carrier(eX, ea, er), [eX, ea, er])
    assert G.derivative_quality() == Q.PIECEWISE
    x = dl.MultiForm(G.domain_space)
    x[0], x[1], x[2] = X, a, rho
    y = dl.MultiForm(G.range_space)
    G.apply(x, y)
    d = y[0].copy()
    d -= ip(X, a)
    assert d.norm("max") < 1e-13 * (1 + y[0].norm("max"))
    v, w = dl.MultiForm(G.domain_space), dl.MultiForm(G.range_space)
    for i in range(3):
        v[i] = random_form(G.domains[i], 6 + i)
    w[0] = random_form(ip.range, 9)
    assert dl.check_adjoint(G, x, v, w, kind=dl.Linearization.PIECEWISE) < 1e-12
    # The node itself takes the carrier as its fifth input.
    assert ip.frozen_extrusion(eX, ea, eX, ea, carrier=er) is not None
    with pytest.raises(TypeError):
        ip.frozen_extrusion(eX, ea, eX, ea)


def test_block_limiter_derivatives():
    # A face bound and a mixing ratio on block stencils: the derivatives of the active branch in both arguments
    # through the limiter's node (four inputs with the face bound alone, five with the carrier).
    recon = dl.ReconstructionOptions(5, dl.WenoWeights.JIANG_SHU, epsilon_scale=dl.EpsilonScale.FIXED,
                                     fixed_epsilon=1e-2)
    sch = dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=recon, velocity_order=4, bound=dl.FaceBound.POSITIVE,
                             stencil=dl.ExtrusionStencil.BLOCK)
    M = manifold(2, 10, stencil_width=sch.stencil_width)
    XS, V = M.space(1, dl.Orientation.TWISTED), M.space(2, dl.Orientation.TWISTED)
    rho = positive_form(V, 5)
    X, a = positive_form(XS, 1), positive_form(V, 2)
    eX, ea, er = dl.Expr.argument(XS, "X"), dl.Expr.argument(V, "alpha"), dl.Expr.argument(V, "rho")
    for ip in (dl.InteriorProduct(XS, V, sch), dl.InteriorProduct(XS, V, sch, carrier=rho, lower=0.0, upper=10.0)):
        assert ip.has_piecewise_jacobian_left and ip.has_piecewise_jacobian_right
        assert ip.differentiability(0) == Q.PIECEWISE and ip.differentiability(1) == Q.PIECEWISE
        check_linear(ip.piecewise_jacobian_left(X, a))
        check_linear(ip.piecewise_jacobian_right(X, a))
        G = dl.ComposedOperator(ip(eX, ea), [eX, ea])
        x = dl.MultiForm(G.domain_space)
        x[0], x[1] = X, a
        v, w = dl.MultiForm(G.domain_space), dl.MultiForm(G.range_space)
        for i in range(2):
            v[i] = random_form(G.domains[i], 6 + i)
        w[0] = random_form(ip.range, 9)
        assert dl.check_adjoint(G, x, v, w, kind=dl.Linearization.PIECEWISE) < 1e-12
    assert dl.InteriorProduct(XS, V, sch).frozen_extrusion(eX, ea, eX, ea) is not None


def test_trisk_nodes():
    # TriskQ.node and MassFluxRatio.node: the values of the operators they wrap, in graphs with their derivatives.
    M = manifold(2, 12, stencil_width=3)
    T0, T1, T2 = (M.space(k, dl.Orientation.TWISTED) for k in (0, 1, 2))
    S1 = M.space(1, dl.Orientation.STRAIGHT)
    q, F, u = random_form(T0, 1), random_form(T1, 2), random_form(S1, 3)
    Q_ = dl.TriskQ(T1, edge=dl.QEdgeReconstruction.APVM, velocity=u)
    eq, eF, eu = dl.Expr.argument(T0, "q"), dl.Expr.argument(T1, "F"), dl.Expr.argument(S1, "u")
    G = dl.ComposedOperator(Q_.node(eq, eF, eu), [eq, eF, eu])
    x = dl.MultiForm(G.domain_space)
    x[0], x[1], x[2] = q, F, u
    y = dl.MultiForm(G.range_space)
    G.apply(x, y)
    d = y[0].copy()
    d -= Q_(q, F)
    assert d.norm("max") < 1e-13 * (1 + y[0].norm("max"))
    assert G.derivative_quality() == Q.PIECEWISE
    v, w = dl.MultiForm(G.domain_space), dl.MultiForm(G.range_space)
    for i in range(3):
        v[i] = random_form(G.domains[i], 4 + i)
    w[0] = random_form(S1, 9)
    assert dl.check_adjoint(G, x, v, w, kind=dl.Linearization.PIECEWISE) < 1e-12
    h = dl.trisk_cell_measures(T2)
    noise = random_form(T2, 10)
    noise.vec.pointwiseMult(noise.vec, h.vec)
    h.vec.axpy(0.2, noise.vec)
    Gs = random_form(S1, 11)
    R = dl.MassFluxRatio(h, F, reconstruction=dl.DepthReconstruction.UPWIND)
    eh, eG = dl.Expr.argument(T2, "h"), dl.Expr.argument(S1, "G")
    H = dl.ComposedOperator(dl.MassFluxRatio.node(eh, eF, eG, reconstruction=dl.DepthReconstruction.UPWIND,
                                                  part="gradient"), [eh, eF, eG])
    x = dl.MultiForm(H.domain_space)
    x[0], x[1], x[2] = h, F, Gs
    y = dl.MultiForm(H.range_space)
    H.apply(x, y)
    d = y[0].copy()
    d -= R.pairing_adjoint()(Gs)
    assert d.norm("max") < 1e-13 * (1 + y[0].norm("max"))
    assert H.derivative_quality() == Q.PIECEWISE
    md = R.mass_derivative(Gs)
    assert md.range.type == S1.type
    check_linear(md)
    with pytest.raises(TypeError):
        dl.MassFluxRatio.node(eh, eF, eG, part="other")
    # The exact derivatives with WENO (the weights differentiated): a Taylor
    # test along a direction of the mass or the PV.
    Rw = dl.MassFluxRatio(h, F, reconstruction=dl.DepthReconstruction.WENO)
    Qw = dl.TriskQ(T1, edge=dl.QEdgeReconstruction.WENO, velocity=u)
    dh, dq = random_form(T2, 12), random_form(T0, 13)
    dh.vec.pointwiseMult(dh.vec, dl.trisk_cell_measures(T2).vec)
    em = Rw.exact_mass_derivative(F)
    check_linear(em)
    check_linear(Qw.exact_jacobian_left(q, F))
    r0, rq = Rw(F), Qw(q, F)

    def taylor(value, slope, x, dx):
        errs = []
        for k in range(4):
            eps = 1e-3 / 2 ** k
            xe = x.copy()
            xe.vec.axpy(eps, dx.vec)
            e = value(xe)
            e.vec.axpy(-1.0, value(x).vec)
            e.vec.axpy(-eps, slope.vec)
            errs.append(e.norm("max"))
        return errs

    def mass_value(he):
        return dl.MassFluxRatio(he, F, reconstruction=dl.DepthReconstruction.WENO)(F)

    for errs in (taylor(mass_value, em(dh), h, dh),
                 taylor(lambda qe: Qw(qe, F), Qw.exact_jacobian_left(q, F)(dq), q, dq)):
        assert all(errs[i - 1] / errs[i] > 3.0 for i in range(1, len(errs))), errs
    assert r0.norm("max") > 0 and rq.norm("max") > 0


def test_derivative_operators_and_checks():
    V0 = manifold(2, 6).space(0, dl.Orientation.STRAIGHT)
    w00 = dl.Wedge(V0, V0, dl.CupProduct())
    c = positive_form(V0, 5)
    f, g = dl.Expr.argument(V0, "f"), dl.Expr.argument(V0, "g")
    G = dl.ComposedOperator([pw.exp(w00(f, g)) * dl.Expr.parameter(c), pw.log(f) * g], [f, g])
    x = dl.MultiForm(G.domain_space)
    x[0], x[1] = positive_form(V0, 6), positive_form(V0, 7)
    v, u = dl.MultiForm(G.domain_space), dl.MultiForm(G.domain_space)
    w = dl.MultiForm(G.range_space)
    for i in range(2):
        v[i], u[i], w[i] = random_form(V0, 8 + i), random_form(V0, 10 + i), random_form(V0, 12 + i)
    T = G.tangent_operator()
    assert T is G.tangent_operator()
    assert T.num_arguments == 4
    y, yt = dl.MultiForm(G.range_space), dl.MultiForm(T.range_space)
    G.apply_jacobian(x, v, y)
    xt = dl.MultiForm(T.domain_space)
    for i in range(2):
        xt[i], xt[2 + i] = x[i], v[i]
    T.apply(xt, yt)
    d = yt.copy()
    d -= y
    assert d.norm("max") < 1e-12 * (1 + y.norm("max"))
    assert G.adjoint_operator().num_arguments == 4
    assert G.second_order_adjoint_operator().num_arguments == 8
    assert dl.check_adjoint(G, x, v, w) < 1e-12
    assert G.derivative_quality(2) == Q.EXACT
    r, sym = dl.check_second_derivative(G, x, v, u, w)
    assert sym < 1e-12
    assert sum(r[i - 1] / r[i] > 3.5 for i in range(1, len(r))) >= len(r) - 2
    # A linear operator.
    d1 = dl.ExteriorDerivative(V0)
    assert dl.check_adjoint(d1, random_form(V0, 20), random_form(d1.range, 21)) < 1e-14


def _arr(f):
    return f.vec.getArray(readonly=True)


def _set(f, a):
    f.vec.setArray(a)


def _quadratic(r):
    return sum(r[i] < 1e-12 or r[i - 1] / r[i] > 3.5 for i in range(1, len(r))) >= len(r) - 2


class Cube(dl.NonlinearOperator):
    """F(x) = x^3 on 0-forms, with its second derivatives."""

    def __init__(self, V):
        self.domain = self.range = V

    def apply(self, x, y):
        _set(y, _arr(x) ** 3)

    def jacobian(self, x):
        d = x.copy()
        _set(d, 3 * _arr(x) ** 2)
        return dl.diagonal(d)

    def apply_second_derivative(self, x, v1, v2, y):
        _set(y, 6 * _arr(x) * _arr(v1) * _arr(v2))

    def apply_second_derivative_transpose(self, x, v, w, z):
        _set(z, 6 * _arr(x) * _arr(v) * _arr(w))


class Square(dl.NonlinearOperator):
    """F(x) = x^2 on 0-forms, without second derivatives."""

    def __init__(self, V):
        self.domain = self.range = V

    def apply(self, x, y):
        _set(y, _arr(x) ** 2)

    def jacobian(self, x):
        d = x.copy()
        _set(d, 2 * _arr(x))
        return dl.diagonal(d)


class SquareTimes(dl.NaryOperator):
    """G(a, b) = a^2 b on 0-forms, with its second derivatives."""

    def __init__(self, V):
        self.inputs, self.range = (V, V), V

    def apply(self, x, y):
        _set(y, _arr(x[0]) ** 2 * _arr(x[1]))

    def is_linear_in(self, s):
        return s == 1

    def derivative(self, s, x):
        d = x[0].copy()
        a, b = _arr(x[0]), _arr(x[1])
        _set(d, 2 * a * b if s == 0 else a**2)
        return dl.diagonal(d)

    def apply_second_derivative(self, s, t, x, v, u, y):
        a, b = _arr(x[0]), _arr(x[1])
        if s == 1 and t == 1:
            _set(y, 0 * a)
        elif s == 0 and t == 0:
            _set(y, 2 * b * _arr(v) * _arr(u))
        else:
            _set(y, 2 * a * _arr(v) * _arr(u))

    def apply_second_derivative_transpose(self, s, t, x, v, w, z):
        a, b = _arr(x[0]), _arr(x[1])
        if s == 1 and t == 1:
            _set(z, 0 * a)
        elif s == 0 and t == 0:
            _set(z, 2 * b * _arr(v) * _arr(w))
        else:
            _set(z, 2 * a * _arr(v) * _arr(w))


class Product(dl.NaryOperator):
    """G(a, b) = a b on 0-forms: bilinear, so the default second derivatives apply."""

    def __init__(self, V):
        self.inputs, self.range = (V, V), V

    def apply(self, x, y):
        _set(y, _arr(x[0]) * _arr(x[1]))

    def is_linear_in(self, s):
        return True

    def derivative(self, s, x):
        return dl.diagonal(x[1 - s].copy())


def _point(G, seeds):
    x, v, u = (dl.MultiForm(G.domain_space) for _ in range(3))
    for i in range(G.num_arguments):
        V = G.domains[i]
        x[i], v[i], u[i] = positive_form(V, seeds + i), random_form(V, seeds + 10 + i), random_form(V, seeds + 20 + i)
    w = dl.MultiForm(G.range_space)
    w[0] = random_form(G.range, seeds + 30)
    return x, v, u, w


def test_second_derivatives_of_pointwise_nodes():
    V0 = manifold(2, 6).space(0, dl.Orientation.STRAIGHT)
    f, g = dl.Expr.argument(V0, "f"), dl.Expr.argument(V0, "g")
    smooth = dl.ComposedOperator(pw.atan2(f, g) + pw.pow(f, g), [f, g])
    assert smooth.derivative_quality(2) == Q.EXACT
    assert smooth.derivative_quality(3) == Q.EXACT
    x, v, u, w = _point(smooth, 40)
    r, sym = dl.check_second_derivative(smooth, x, v, u, w)
    assert sym < 1e-12
    assert _quadratic(r)
    kinks = dl.ComposedOperator(pw.abs(f - 1.0) * f + pw.max(f, g) * g, [f, g])
    assert kinks.derivative_quality(2) == Q.PIECEWISE
    r, sym = dl.check_second_derivative(kinks, x, v, u, w, h0=1e-7, kind=dl.Linearization.PIECEWISE)
    assert sym < 1e-12
    # D^2 G[v, u] against the transpose: <w, D^2 G[v, u]> = <(D^2 G[v])^T w, u>.
    y, z = dl.MultiForm(smooth.range_space), dl.MultiForm(smooth.domain_space)
    smooth.apply_second_derivative(x, v, u, y)
    smooth.apply_second_derivative_transpose(x, v, w, z)
    assert abs(y.vec.dot(w.vec) - z.vec.dot(u.vec)) < 1e-12 * (1 + abs(y.vec.dot(w.vec)))
    assert np.array_equal(_arr(pw.sign(random_form(V0, 1))), np.sign(_arr(random_form(V0, 1))))
    assert dl.PointwiseMap(V0, "abs").has_second_derivative
    assert dl.PointwiseMap(V0, "step").differentiability(1) == Q.PIECEWISE


def test_python_nonlinear_second_derivatives():
    V0 = manifold(2, 6).space(0, dl.Orientation.STRAIGHT)
    F = Cube(V0)
    assert F.has_second_derivative
    assert F.differentiability(2) == Q.EXACT
    x, v, u, w = positive_form(V0, 1), random_form(V0, 2), random_form(V0, 3), random_form(V0, 4)
    r, sym = F.check_second_derivative(x, v, u, w)
    assert sym < 1e-12 and _quadratic(r)
    f = dl.Expr.argument(V0, "f")
    G = dl.ComposedOperator(F(f) * pw.exp(f), [f])
    assert G.derivative_quality(2) == Q.EXACT
    y = V0.zeros()
    G.apply_second_derivative(x, v, u, y)
    r, sym = dl.check_second_derivative(G, x, v, u, w)
    assert sym < 1e-12 and _quadratic(r)
    # Without second-derivative methods: no exact second derivative, and the graph says so.
    S = Square(V0)
    assert not S.has_second_derivative
    assert S.differentiability(2) == Q.NONE
    with pytest.raises(TypeError):
        S.apply_second_derivative(x, v, u, y)
    H = dl.ComposedOperator(S(f) * f, [f])
    assert H.derivative_quality(1) == Q.EXACT
    assert H.derivative_quality(2) != Q.EXACT
    with pytest.raises(Exception):
        H.apply_second_derivative(x, v, u, y)
    # C++ operators through the base class.
    P = dl.PointwiseMap(V0, "exp")
    assert P.has_second_derivative
    r, sym = P.check_second_derivative(x, v, u, w)
    assert sym < 1e-12 and _quadratic(r)


def test_python_nary_operators():
    V0 = manifold(2, 6).space(0, dl.Orientation.STRAIGHT)
    f, g = dl.Expr.argument(V0, "f"), dl.Expr.argument(V0, "g")
    for op in (SquareTimes(V0), Product(V0)):
        assert op.has_second_derivative(0, 1)
        G = dl.ComposedOperator(pw.exp(op(f, g)) + op(f, f), [f, g])
        assert G.derivative_quality(1) == Q.EXACT
        assert G.derivative_quality(2) == Q.EXACT
        x, v, u, w = _point(G, 50)
        # The node evaluates.
        y = G(x)
        a, b = _arr(x[0]), _arr(x[1])
        ref = (a**2 * b if isinstance(op, SquareTimes) else a * b)
        same = (a**3 if isinstance(op, SquareTimes) else a * a)
        assert np.allclose(_arr(y[0]), np.exp(ref) + same)
        assert dl.check_adjoint(G, x, v, w) < 1e-12
        r, sym = dl.check_second_derivative(G, x, v, u, w)
        assert sym < 1e-12 and _quadratic(r)
    with pytest.raises(TypeError):
        SquareTimes(V0)(f)
    # Square in input 0 of a node linear in input 1 only: no default second derivative.

    class Plain(SquareTimes):
        apply_second_derivative = dl.NaryOperator.apply_second_derivative
        apply_second_derivative_transpose = dl.NaryOperator.apply_second_derivative_transpose

    p = Plain(V0)
    assert not p.has_second_derivative(0, 0)
    assert p.has_second_derivative(1, 1)
    assert dl.ComposedOperator(p(f, g), [f, g]).derivative_quality(2) != Q.EXACT


def test_hessian_actions_and_riesz():
    V0 = manifold(2, 6).space(0, dl.Orientation.STRAIGHT)
    u = dl.Expr.argument(V0, "u")
    ip = dl.InnerProduct(V0)
    # A quadratic functional: the Hessian action is the star of v, its Riesz representative v.
    F = dl.ComposedFunctional(0.5 * dl.inner(u, u), [u])
    x, v = positive_form(V0, 1), random_form(V0, 2)
    h = V0.dual_space().zeros()
    F.hessian_action(x, v, h)
    r = ip.riesz(h)
    d = r.copy()
    d -= v
    assert d.norm("max") < 1e-12
    # Nonlinear: the Hessian action is the derivative of the gradient.
    E = dl.ComposedFunctional(dl.inner(pw.exp(u), u) + dl.integral(u) ** 2, [u])
    E.hessian_action(x, v, h)
    g0, g1 = V0.dual_space().zeros(), V0.dual_space().zeros()
    eps = 1e-6
    xp, xm = x.copy(), x.copy()
    xp.axpy(eps, v)
    xm.axpy(-eps, v)
    E.gradient(xp, g1)
    E.gradient(xm, g0)
    g1 -= g0
    assert np.allclose(_arr(h), _arr(g1) * 0.5 / eps, rtol=1e-6, atol=1e-8)
    # The covector form: c = signs of the pairing applied to h; riesz takes either.
    c = V0.zeros()
    E.hessian_covector(x, v, c)
    r1, r2 = ip.riesz(h), dl.riesz(c, ip)
    assert np.allclose(_arr(r1), _arr(r2), rtol=1e-10, atol=1e-12)


def test_second_derivatives_of_the_weights():
    # A WENO interior product: second derivatives in every pair of arguments (the second derivative of the
    # weights in (alpha, alpha)), their second-order adjoints, and a twice-differentiable graph.
    M = manifold(2, 8, stencil_width=3)
    XS, V = M.space(1, dl.Orientation.TWISTED), M.space(2, dl.Orientation.TWISTED)
    ip = dl.InteriorProduct(XS, V, dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=fixed(5)))
    assert ip.differentiability(1, 2) == Q.PIECEWISE  # the sign switch
    X, a = positive_form(XS, 1), smooth_form(V, 2)
    v, u, w = random_form(V, 3), random_form(V, 4), random_form(ip.range, 5)
    assert all(ip.has_second_derivative(s, t) for s in (0, 1) for t in (0, 1))
    y = ip.apply_second_derivative(1, 1, X, a, v, u)
    rem = []
    for h in (1e-4, 2.5e-5, 6.25e-6):
        p = a.copy()
        p.vec.axpy(h, v.vec)
        d = ip.piecewise_jacobian_right(X, p)(u)
        d -= ip.piecewise_jacobian_right(X, a)(u)
        d.vec.axpy(-h, y.vec)
        rem.append(d.norm("max"))
    assert rem[1] < rem[0] / 12 and rem[2] < rem[1] / 12
    z = ip.apply_second_derivative_transpose(1, 1, X, a, v, w)
    assert abs(y.vec.dot(w.vec) - z.vec.dot(u.vec)) < 1e-11 * (1 + y.norm("max") * w.norm("max"))
    vx = random_form(XS, 6)
    y = ip.apply_second_derivative(0, 1, X, a, vx, u)
    z = ip.apply_second_derivative_transpose(0, 1, X, a, vx, w)
    assert abs(y.vec.dot(w.vec) - z.vec.dot(u.vec)) < 1e-11 * (1 + y.norm("max") * w.norm("max"))
    e = dl.Expr.argument(V, "alpha")
    G = dl.ComposedOperator(ip(dl.Expr.parameter(X), e), [e])
    assert G.derivative_quality(2) == Q.EXACT
    L = dl.LieDerivative(X, V, dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=fixed(5)))
    assert L.has_second_derivative
    assert L.differentiability(2) == Q.EXACT


@pytest.mark.parametrize("stencil", [dl.ExtrusionStencil.BLOCK, dl.ExtrusionStencil.DIRECTIONAL])
def test_weight_derivatives_on_block_stencils(stencil):
    # Block and directional candidates: the second derivative of the weights in (alpha, alpha) against the
    # first derivative of the active branch, its second-order adjoint, and the declared qualities. (Jiang-Shu
    # weights: the Z weights' tau has kinks that steps can straddle.)
    recon = dl.ReconstructionOptions(5, dl.WenoWeights.JIANG_SHU, epsilon_scale=dl.EpsilonScale.FIXED,
                                     fixed_epsilon=1e-2)
    s = dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=recon, stencil=stencil)
    M = manifold(2, 12, stencil_width=s.stencil_width)
    XS, V = M.space(1, dl.Orientation.TWISTED), M.space(2, dl.Orientation.TWISTED)
    ip = dl.InteriorProduct(XS, V, s)
    assert ip.differentiability(1, 2) == Q.PIECEWISE  # the sign switch
    assert all(ip.has_second_derivative(a, b) for a in (0, 1) for b in (0, 1))
    X, a = positive_form(XS, 1), smooth_form(V, 2)
    v, u, w = random_form(V, 3), random_form(V, 4), random_form(ip.range, 5)
    y = ip.apply_second_derivative(1, 1, X, a, v, u)
    rem = []
    for h in (1e-3, 2.5e-4, 6.25e-5):
        p = a.copy()
        p.vec.axpy(h, v.vec)
        d = ip.piecewise_jacobian_right(X, p)(u)
        d -= ip.piecewise_jacobian_right(X, a)(u)
        d.vec.axpy(-h, y.vec)
        rem.append(d.norm("max"))
    assert rem[1] < rem[0] / 12 and rem[2] < rem[1] / 12
    z = ip.apply_second_derivative_transpose(1, 1, X, a, v, w)
    assert abs(y.vec.dot(w.vec) - z.vec.dot(u.vec)) < 1e-11 * (1 + y.norm("max") * w.norm("max"))
    assert ip.differentiability(1) == Q.EXACT and ip.differentiability(0) == Q.PIECEWISE
    e = dl.Expr.argument(V, "alpha")
    assert dl.ComposedOperator(ip(dl.Expr.parameter(X), e), [e]).derivative_quality(2) == Q.EXACT


def test_trisk_closure_nodes():
    # The TRiSK closures as graph nodes: the values of set_wall_bernoulli,
    # set_radiation_bernoulli, wall_circulation_tendency, set_open_pv and
    # set_radiation_flux, and the derivative graphs of a graph built on them.
    topo = dl.StagTopology((8, 8), boundary=dl.Boundary.GHOSTED)
    right = dl.BoundaryRegion.face(0, dl.Side.HIGH)
    # twisted_on_primal: the wall closure.
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo), dl.GridMapping.twisted_on_primal())
    S0, S1 = M.space(0, dl.Orientation.STRAIGHT), M.space(1, dl.Orientation.STRAIGHT)
    T0, T1 = M.space(0, dl.Orientation.TWISTED), M.space(1, dl.Orientation.TWISTED)
    closure = dl.TriskWallClosure(S1, open=[right])
    QF, B, F = random_form(S1, 1), random_form(S0, 2), random_form(T1, 3)
    q, qin = random_form(T0, 4), random_form(T0, 5)
    eQF, eB, eF = dl.Expr.argument(S1, "QF"), dl.Expr.argument(S0, "B"), dl.Expr.argument(T1, "F")
    eq, ein = dl.Expr.argument(T0, "q"), dl.Expr.argument(T0, "q_in")
    eBr = closure.radiation_bernoulli_node(eF, closure.wall_bernoulli_node(eQF, eB), 1.3, 0.9)
    ut = closure.circulation_tendency_node(dl.ExteriorDerivative(S0)(eBr) + eQF, eBr, eq, eF, ein)
    G = dl.ComposedOperator([eBr, ut], [eQF, eB, eF, eq, ein], "closure")
    x = dl.MultiForm(G.domain_space)
    for i, f in enumerate((QF, B, F, q, qin)):
        x[i] = f
    y = dl.MultiForm(G.range_space)
    G.apply(x, y)
    Bw = B.copy()
    closure.set_wall_bernoulli(QF, Bw)
    closure.set_radiation_bernoulli(F, 1.3, 0.9, Bw)
    d = y[0].copy()
    d -= Bw
    assert d.norm("max") < 1e-13
    want = dl.ExteriorDerivative(S0)(Bw)
    want += QF
    want.set_boundary_values(closure.wall_circulation_tendency(Bw, q, F, qin))
    d = y[1].copy()
    d -= want
    assert d.norm("max") < 1e-12
    assert abs((y[1].data_dot(y[1]) - want.data_dot(want))) < 1e-10 * (1 + want.data_dot(want))
    assert abs((y[1].data_dot(want) - want.data_dot(want))) < 1e-10 * (1 + want.data_dot(want))
    v, w = dl.MultiForm(G.domain_space), dl.MultiForm(G.range_space)
    for i in range(5):
        v[i] = random_form(G.domains[i], 10 + i)
    for i in range(2):
        w[i] = random_form(G.ranges[i], 20 + i)
    assert dl.check_adjoint(G, x, v, w, kind=dl.Linearization.PIECEWISE) < 1e-12
    with pytest.raises(TypeError):
        closure.circulation_tendency_node(eQF, eB, eq)
    # straight_on_primal: the open boundary.
    M2 = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo), dl.GridMapping.straight_on_primal())
    S0, T0, T1 = M2.space(0, dl.Orientation.STRAIGHT), M2.space(0, dl.Orientation.TWISTED), M2.space(1, dl.Orientation.TWISTED)
    ob = dl.TriskOpenBoundary(T1, [right])
    B, q, qin, F = random_form(S0, 6), random_form(T0, 7), random_form(T0, 8), random_form(T1, 9)
    qin.set_boundary_values(random_form(T0.boundary_space(), 10))
    eB, eq, ein, eF = (dl.Expr.argument(V, n) for V, n in ((S0, "B"), (T0, "q"), (T0, "q_in"), (T1, "F")))
    eqd = ob.open_pv_node(eF, ein, eq)
    eFr = ob.radiation_flux_node(eB, eqd, eF, 1.3, 0.9)
    both = dl.TriskOpenBoundary(T1, [dl.BoundaryRegion.face(0, dl.Side.LOW), right])
    eFs = both.slot_flux_node(eF, eF, eFr)
    with pytest.raises(Exception):
        both.slot_flux_node(eF, eF)
    G = dl.ComposedOperator([eqd, eFr, eFs], [eB, eq, ein, eF], "open")
    x = dl.MultiForm(G.domain_space)
    for i, f in enumerate((B, q, qin, F)):
        x[i] = f
    y = dl.MultiForm(G.range_space)
    G.apply(x, y)
    qd = q.copy()
    ob.set_open_pv(F, qin, qd)
    Fr = F.copy()
    ob.set_radiation_flux(B, qd, 1.3, 0.9, Fr)
    for got, want in ((y[0], qd), (y[1], Fr)):
        d = got.copy()
        d -= want
        assert d.norm("max") < 1e-13
        assert abs(got.data_dot(want) - want.data_dot(want)) < 1e-10 * (1 + want.data_dot(want))
    v, w = dl.MultiForm(G.domain_space), dl.MultiForm(G.range_space)
    for i in range(4):
        v[i] = random_form(G.domains[i], 30 + i)
    for i in range(2):
        w[i] = random_form(G.ranges[i], 40 + i)
    assert dl.check_adjoint(G, x, v, w, kind=dl.Linearization.PIECEWISE) < 1e-12
