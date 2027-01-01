"""Reference states of the extrusion reconstructions from Python."""

import numpy as np
import pytest

import declib as dl

from test_composed import check_nonlinear
from test_contract import check_linear, manifold, random_form


def setup(n=2, N=8, boundary=dl.Boundary.PERIODIC):
    M = manifold(n, N, boundary=boundary, stencil_width=4)
    V = M.space(n, dl.Orientation.STRAIGHT)
    X = random_form(M.space(n - 1, dl.Orientation.TWISTED), seed=1)
    return M, V, X


@pytest.mark.parametrize("reconstruction", [dl.Reconstruction.UPWIND, dl.Reconstruction.WENO3,
                                            dl.Reconstruction.WENO5])
def test_offset_family_is_exact(reconstruction):
    # At alpha_ref + c (constant density) every rule gives the centered interior product.
    M, V, X = setup()
    ref = random_form(V, seed=2)
    ip = dl.InteriorProduct(X.space, V, dl.ExtrusionScheme(reconstruction), reference=ref)
    centered = dl.InteriorProduct(X.space, V, dl.ExtrusionScheme(dl.Reconstruction.CENTERED))
    assert ip.reference is ref
    for c in (0.0, 0.7, -2.5):
        a = ref.copy()
        a.vec.shift(c)
        t, tc = ip(X, a), centered(X, a)
        t.axpy(-1.0, tc)
        assert t.norm("max") < 1e-12 * max(1.0, tc.norm("max"))


def test_linearization_lift_and_contract():
    M, V, X = setup(boundary=dl.Boundary.GHOSTED)
    ref, a = random_form(V, seed=3), random_form(V, seed=4)
    ip = dl.InteriorProduct(X.space, V, dl.ExtrusionScheme(dl.Reconstruction.WENO5), reference=ref)
    t = ip(X, a)
    r = ip.linearization_lift(X, a)
    J = ip.linearization(X, a)
    r.axpy(1.0, J(a))
    r.axpy(-1.0, t)
    assert r.norm("max") < 1e-12 * max(1.0, t.norm("max"))
    check_linear(J)
    with pytest.raises(TypeError):
        ip.fix_left(X)


@pytest.mark.parametrize("reconstruction", [dl.Reconstruction.UPWIND, dl.Reconstruction.WENO5])
def test_lie_derivative(reconstruction):
    M, V, X = setup(n=2)
    W = M.space(1, dl.Orientation.STRAIGHT)
    ref, a = random_form(W, seed=5), random_form(W, seed=6)
    scheme = dl.ExtrusionScheme(reconstruction)
    L = dl.LieDerivative(X, W, scheme, reference=ref)
    Lc = dl.LieDerivative(X, W, dl.ExtrusionScheme(dl.Reconstruction.CENTERED))
    y, yc = W.zeros(), W.zeros()
    L.apply(ref, y)
    Lc.apply(ref, yc)
    y.axpy(-1.0, yc)
    assert y.norm("max") < 1e-12 * max(1.0, yc.norm("max"))
    assert L.has_exact_jacobian
    if reconstruction == dl.Reconstruction.UPWIND:
        # Affine: L(a) - L(ref) is the Jacobian applied to a - ref.
        da = a.copy()
        da.axpy(-1.0, ref)
        dl_ = L(a)
        dl_.axpy(-1.0, L(ref))
        dl_.axpy(-1.0, L.jacobian(a)(da))
        assert dl_.norm("max") < 1e-12
        check_linear(L.jacobian(a))
    else:
        check_nonlinear(L, a)
    # Validation: a reference outside the space, and a mixing ratio with a reference.
    with pytest.raises(TypeError):
        dl.LieDerivative(X, W, scheme, reference=random_form(V))
    with pytest.raises(TypeError):
        dl.InteriorProduct(X.space, V, scheme, carrier=random_form(V), reference=random_form(V))


def positive_form(V, seed):
    f = random_form(V, seed=seed)
    f.vec.shift(2.0)
    return f


def centered_faces(XS, beta):
    # The centered face densities of beta, scaled by one number per face: along the unit flux.
    one = XS.zeros()
    one.vec.set(1.0)
    return dl.InteriorProduct(XS, beta.space, dl.ExtrusionScheme(dl.Reconstruction.CENTERED))(one, beta)


@pytest.mark.parametrize("reconstruction", [dl.Reconstruction.UPWIND, dl.Reconstruction.WENO5,
                                            dl.Reconstruction.CENTERED])
def test_ratio_reference(reconstruction):
    # (alpha_ref / rho_ref + c) rho is transported as (sigma_f + c) times the carrier's flux, sigma_f the
    # centered face ratio; supplied face ratios equal to it give the same operator; the Lie derivative is
    # d of the interior product and passes the contract.
    M = manifold(2, 8, stencil_width=4)
    T = M.space(2, dl.Orientation.TWISTED)
    XS = M.space(1, dl.Orientation.TWISTED)
    X = random_form(XS, seed=1)
    ref, ref_rho, rho = random_form(T, seed=2), positive_form(T, 3), positive_form(T, 4)
    scheme = dl.ExtrusionScheme(reconstruction)
    ip = dl.InteriorProduct(XS, T, scheme, carrier=rho, reference=ref, reference_carrier=ref_rho)
    assert ip.reference_carrier is ref_rho
    sigma_f = centered_faces(XS, ref)
    sigma_f.vec.pointwiseDivide(sigma_f.vec, centered_faces(XS, ref_rho).vec)
    t_rho = dl.InteriorProduct(XS, T, scheme)(X, rho)
    for c in (0.0, 0.7, -2.5):
        a = ref.copy()
        a.vec.pointwiseDivide(ref.vec, ref_rho.vec)
        a.vec.shift(c)
        a.vec.pointwiseMult(a.vec, rho.vec)
        expect = sigma_f.copy()
        expect.vec.shift(c)
        expect.vec.pointwiseMult(expect.vec, t_rho.vec)
        t = ip(X, a)
        t.axpy(-1.0, expect)
        assert t.norm("max") < 1e-12 * max(1.0, expect.norm("max"))
    supplied = dl.InteriorProduct(XS, T, scheme, carrier=rho, reference=ref, reference_carrier=ref_rho,
                                  reference_face_values=sigma_f)
    a = random_form(T, seed=5)
    t, ts = ip(X, a), supplied(X, a)
    ts.axpy(-1.0, t)
    assert ts.norm("max") < 1e-12 * max(1.0, t.norm("max"))
    check_linear(ip.linearization(X, a))
    L = dl.LieDerivative(X, T, scheme, carrier=rho, reference=ref, reference_carrier=ref_rho)
    y = T.zeros()
    L.apply(a, y)
    dt = dl.ExteriorDerivative(XS)(t)
    y.axpy(-1.0, dt)
    assert y.norm("max") < 1e-12 * max(1.0, dt.norm("max"))
    if reconstruction == dl.Reconstruction.WENO5:
        check_nonlinear(L, a)
    else:
        check_linear(L.jacobian(a))
    with pytest.raises(TypeError):
        dl.InteriorProduct(XS, T, scheme, reference=ref, reference_carrier=ref_rho)
    # Finite bounds limit the ratio (upwind-biased schemes only).
    if reconstruction == dl.Reconstruction.CENTERED:
        with pytest.raises(TypeError):
            dl.InteriorProduct(XS, T, scheme, carrier=rho, lower=-1e3, reference=ref, reference_carrier=ref_rho)
    else:
        bounded = dl.InteriorProduct(XS, T, scheme, carrier=rho, lower=-1e3, upper=1e3, reference=ref,
                                     reference_carrier=ref_rho)
        check_linear(bounded.linearization(X, a))
    with pytest.raises(TypeError):
        dl.InteriorProduct(XS, T, dl.ExtrusionScheme(dl.Reconstruction.WENO5, bound=dl.FaceBound.POSITIVE),
                           carrier=rho, reference=ref, reference_carrier=ref_rho)


def test_supplied_offset_faces():
    # An offset reference with supplied face values: at the reference the transport is the face value times
    # the centered transport of the unit density.
    M, V, X = setup()
    ref = random_form(V, seed=6)
    faces = random_form(M.space(1, dl.Orientation.STRAIGHT), seed=7)
    ip = dl.InteriorProduct(X.space, V, dl.ExtrusionScheme(dl.Reconstruction.WENO5), reference=ref,
                            reference_face_values=faces)
    mu = V.zeros()
    mu.vec.set(1.0)
    mu.vec.pointwiseMult(mu.vec, dl.pointwise.cell_measures(V).vec)
    expect = dl.InteriorProduct(X.space, V, dl.ExtrusionScheme(dl.Reconstruction.CENTERED))(X, mu)
    expect.vec.pointwiseMult(expect.vec, faces.vec)
    t = ip(X, ref)
    t.axpy(-1.0, expect)
    assert t.norm("max") < 1e-12 * max(1.0, expect.norm("max"))
    with pytest.raises(TypeError):
        dl.InteriorProduct(X.space, M.space(1, dl.Orientation.STRAIGHT),
                           dl.ExtrusionScheme(dl.Reconstruction.WENO5),
                           reference=random_form(M.space(1, dl.Orientation.STRAIGHT)), reference_face_values=faces)


@pytest.mark.parametrize("order", [4, 6])
def test_centered_orders(order):
    # Centered reconstructions of order 4 and 6: bilinear (the frozen operators pass the contract), named and
    # sized like the C++ scheme, and of their order on a smooth periodic density with unit velocity.
    scheme = dl.ExtrusionScheme(dl.Reconstruction.CENTERED, centered_order=order)
    assert scheme.name == f"extrusion-centered{order}"
    assert scheme.stencil_width == order // 2
    M, V, X = setup()
    ip = dl.InteriorProduct(X.space, V, scheme)
    assert ip._impl.name().startswith(f"InteriorProduct(extrusion-centered{order}")
    check_linear(ip.fix_left(X))
    check_linear(ip.fix_right(random_form(V, seed=11)))
    errs = []
    for N in (32, 64):
        M1 = manifold(1, N, stencil_width=3)
        V1 = M1.space(1, dl.Orientation.STRAIGHT)
        X1 = M1.space(0, dl.Orientation.TWISTED).from_function(lambda x: 1.0)
        a = V1.from_function(lambda x: np.sin(2 * np.pi * np.ravel(x)[0]), order=8)
        got = dl.InteriorProduct(X1.space, V1, scheme)(X1, a)
        want = M1.space(0, dl.Orientation.STRAIGHT).from_function(lambda x: np.sin(2 * np.pi * np.ravel(x)[0]))
        got.axpy(-1.0, want)
        errs.append(got.norm("max"))
    assert np.log2(errs[0] / errs[1]) > order - 0.4
    with pytest.raises(ValueError):
        dl.ExtrusionScheme(dl.Reconstruction.CENTERED, centered_order=3)
    with pytest.raises(ValueError):
        dl.ExtrusionScheme(dl.Reconstruction.WENO5, centered_order=4)


def test_reference_face_order():
    M, V, X = setup()
    ref, a = random_form(V, seed=12), random_form(V, seed=13)
    scheme = dl.ExtrusionScheme(dl.Reconstruction.WENO5)
    ip = dl.InteriorProduct(X.space, V, scheme, reference=ref, reference_face_order=4)
    assert ip.reference_face_order == 4
    # At the reference itself the face values are the centered ones of order 4.
    c4 = dl.InteriorProduct(X.space, V, dl.ExtrusionScheme(dl.Reconstruction.CENTERED, centered_order=4))
    t, tc = ip(X, ref), c4(X, ref)
    t.axpy(-1.0, tc)
    assert t.norm("max") < 1e-12 * max(1.0, tc.norm("max"))
    check_linear(ip.linearization(X, a))
    L = dl.LieDerivative(X, V, scheme, reference=ref, reference_face_order=6)
    check_nonlinear(L, a)
    with pytest.raises(TypeError):
        dl.InteriorProduct(X.space, V, scheme, reference=ref, reference_face_order=3)
    with pytest.raises(TypeError):
        dl.InteriorProduct(X.space, V, scheme, reference_face_order=4)


@pytest.mark.parametrize("reconstruction", [dl.Reconstruction.UPWIND, dl.Reconstruction.WENO5])
def test_positive_bound_with_reference(reconstruction):
    # A lake at rest over an island: the depth h = max(0, 1 - b) with the reference -b. With the positive bound
    # the face depths are eta - b_f where the stencil is wet and 0 behind dry cells, so a forward Euler step at
    # the CFL of the bound keeps h nonnegative; the Lie derivative's Jacobian is approximate and passes the
    # contract.
    M = manifold(1, 64, stencil_width=3)
    T = M.space(1, dl.Orientation.TWISTED)
    XS = M.space(0, dl.Orientation.TWISTED)

    def bottom(x):
        return 1.25 * np.exp(-((np.ravel(x)[0] - 0.55) / 0.15) ** 2)

    ref = T.from_function(lambda x: -bottom(x), order=8)
    h = T.from_function(lambda x: max(0.0, 1.0 - bottom(x)) + (0.3 if 0.15 < np.ravel(x)[0] < 0.3 else 0.0),
                        order=8)
    X = XS.from_function(lambda x: np.sin(2 * np.pi * np.ravel(x)[0]) + 0.3)
    scheme = dl.ExtrusionScheme(reconstruction, bound=dl.FaceBound.POSITIVE)
    L = dl.LieDerivative(X, T, scheme, reference=ref)
    assert not L.has_exact_jacobian
    dt = 0.25 / 64 / 1.3
    for _ in range(40):
        k = T.zeros()
        L.apply(h, k)
        h.axpy(-dt, k)
        assert h.vec.min()[1] >= -1e-14
    check_nonlinear(L, h)
    ip = dl.InteriorProduct(XS, T, scheme, reference=ref)
    check_linear(ip.linearization(X, h))
    # Degrees other than n, whose bounds act on each component.
    M2 = manifold(2, 8, stencil_width=3)
    W = M2.space(1, dl.Orientation.STRAIGHT)
    X2, a, r = random_form(M2.space(1, dl.Orientation.TWISTED), seed=7), random_form(W, seed=8), random_form(W, seed=9)
    ip = dl.InteriorProduct(X2.space, W, scheme, reference=r)
    assert not ip.has_exact_jacobian_right
    check_linear(ip.linearization(X2, a))
    check_linear(ip.derivative_in_form(X2, a))


@pytest.mark.parametrize("reconstruction", [dl.Reconstruction.UPWIND, dl.Reconstruction.WENO5,
                                            dl.Reconstruction.PPM])
def test_geometric_carrier_keeps_uniform_states(reconstruction):
    # On a mapped grid the geometric carrier moves a uniform density with a divergence-free flux exactly; the
    # reference path loses it by the reconstruction error of det J.
    from test_declib import _perturbed

    m, jac = _perturbed(eps=0.1)
    topo = dl.StagTopology((8, 8), boundary=dl.Boundary.PERIODIC, stencil_width=3)
    M = dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, m, jacobian=jac))
    V = M.space(2, dl.Orientation.TWISTED)
    psi = M.space(0, dl.Orientation.TWISTED).from_function(
        lambda x, y: np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y) + 0.3 * np.cos(2 * np.pi * y))
    X = dl.ExteriorDerivative(psi.space)(psi)
    alpha = V.from_function(lambda x, y: 1.3)
    d = dl.ExteriorDerivative(M.space(1, dl.Orientation.TWISTED))

    def divergence(scheme):
        f = dl.InteriorProduct(X.space, V, scheme)(X, alpha)
        return d(f).norm("max") / f.norm("max")

    geo = dl.ExtrusionScheme(reconstruction, geometric_carrier=True)
    assert geo.name.endswith("-geometric")
    assert divergence(geo) < 1e-12
    if reconstruction != dl.Reconstruction.UPWIND:
        assert divergence(dl.ExtrusionScheme(reconstruction)) > 1e-6
    ip = dl.InteriorProduct(X.space, V, geo)
    check_linear(ip.linearization(X, random_form(V, seed=3)))
    if reconstruction != dl.Reconstruction.UPWIND:  # linear: the Taylor remainder is round-off already
        check_nonlinear(dl.LieDerivative(X, V, geo), random_form(V, seed=4))


@pytest.mark.parametrize("reconstruction", [dl.Reconstruction.UPWIND, dl.Reconstruction.WENO5,
                                            dl.Reconstruction.PPM])
def test_single_pass_agrees_with_two_passes(reconstruction):
    # An offset reference in one kernel pass (the default) and as two interior products.
    M, V, X = setup()
    ref, a = random_form(V, seed=2), random_form(V, seed=3)
    s = dl.ExtrusionScheme(reconstruction)
    one = dl.InteriorProduct(X.space, V, s, reference=ref)
    two = dl.InteriorProduct(X.space, V, s, reference=ref, reference_single_pass=False)
    d = one(X, a)
    d.axpy(-1.0, two(X, a))
    assert d.norm("max") < 1e-12 * max(1.0, two(X, a).norm("max"))
    L1 = dl.LieDerivative(X, V, s, reference=ref)
    L2 = dl.LieDerivative(X, V, s, reference=ref, reference_single_pass=False)
    d = L1(a)
    d.axpy(-1.0, L2(a))
    assert d.norm("max") < 1e-12 * max(1.0, L2(a).norm("max"))


def test_exact_jacobian_with_a_reference():
    # A differentiable rule (fixed epsilon) keeps its exact Jacobian with an offset reference and with a ratio
    # reference with an unbounded mixing ratio; a limiter that reads the reference makes it Picard.
    M, V, X = setup(N=10)
    recon = dl.ReconstructionOptions(5, dl.WenoWeights.JIANG_SHU, epsilon_scale=dl.EpsilonScale.FIXED,
                                     fixed_epsilon=1e-2)
    s = dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=recon)
    ref, a = random_form(V, seed=2), random_form(V, seed=3)
    ip = dl.InteriorProduct(X.space, V, s, reference=ref)
    assert ip.has_exact_jacobian_right
    check_linear(ip.derivative_in_form(X, a))
    L = dl.LieDerivative(X, V, s, reference=ref)
    assert L.has_exact_jacobian
    check_nonlinear(L, a)
    Vt = M.space(2, dl.Orientation.TWISTED)
    rho, rho_ref = random_form(Vt, seed=4), random_form(Vt, seed=5)
    rho.vec.shift(3.0)
    rho_ref.vec.shift(3.0)
    Lr = dl.LieDerivative(X, Vt, s, carrier=rho, reference=random_form(Vt, seed=6), reference_carrier=rho_ref)
    assert Lr.has_exact_jacobian
    bounded = dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=recon, bound=dl.FaceBound.POSITIVE)
    assert not dl.LieDerivative(X, V, bounded, reference=ref).has_exact_jacobian


@pytest.mark.parametrize("stencil", [dl.ExtrusionStencil.BLOCK, dl.ExtrusionStencil.SECTOR])
def test_limiters_with_a_reference_on_blocks(stencil):
    # On block stencils the limiters read the reference in the kernel as on pencils: where they do not act (a
    # deep lake, wide ratio bounds) the face values are the composition of the unlimited reference; the
    # Lie derivative with a bounded ratio reference passes the contract with its Picard Jacobian.
    M = manifold(2, 12, stencil_width=5)
    T = M.space(2, dl.Orientation.TWISTED)
    XS = M.space(1, dl.Orientation.TWISTED)
    X = random_form(XS, seed=1)
    ref = random_form(T, seed=2)
    h = ref.copy()
    h.vec.shift(50.0)
    ref.vec.shift(40.0)
    plain = dl.ExtrusionScheme(dl.Reconstruction.WENO5, stencil=stencil)
    pos = dl.ExtrusionScheme(dl.Reconstruction.WENO5, stencil=stencil, bound=dl.FaceBound.POSITIVE)
    t, tp = dl.InteriorProduct(XS, T, pos, reference=ref)(X, h), dl.InteriorProduct(XS, T, plain, reference=ref)(X, h)
    t.axpy(-1.0, tp)
    assert t.norm("max") < 1e-12 * tp.norm("max")
    rho, ref_rho = positive_form(T, 3), positive_form(T, 4)
    a = random_form(T, seed=5)
    wide = dl.ExtrusionScheme(dl.Reconstruction.WENO5, stencil=stencil, ratio_bounds=dl.RatioBounds.GLOBAL)
    bounded = dl.InteriorProduct(XS, T, wide, carrier=rho, lower=-1e3, upper=1e3, reference=ref,
                                 reference_carrier=ref_rho)
    unbounded = dl.InteriorProduct(XS, T, plain, carrier=rho, reference=ref, reference_carrier=ref_rho)
    t, tu = bounded(X, a), unbounded(X, a)
    t.axpy(-1.0, tu)
    assert t.norm("max") < 1e-12 * tu.norm("max")
    check_linear(bounded.linearization(X, a))
    L = dl.LieDerivative(X, T, wide, carrier=rho, lower=-1e3, upper=1e3, reference=ref, reference_carrier=ref_rho)
    assert not L.has_exact_jacobian
    check_nonlinear(L, a)


@pytest.mark.parametrize("bound", [dl.FaceBound.MONOTONE, dl.FaceBound.SMOOTH_EXTREMA])
def test_local_bounds_of_a_0_form_with_a_reference(bound):
    # A forward Euler step of L_X f = i_X df, the slopes read as deviations from those of a reference: the new values
    # stay in the range of f (strictly with MONOTONE), and leave it without the bound.
    N = 24
    M = manifold(1, N, stencil_width=4)
    V, W = M.space(0, dl.Orientation.STRAIGHT), M.space(0, dl.Orientation.TWISTED)
    X = W.from_function(lambda x: 1.0 + 0.0 * x)
    f, ref = random_form(V, seed=2), random_form(V, seed=3)

    def step(face_bound):
        # The time step of the bound: kappa = 2 and one axis.
        s = dl.ExtrusionScheme(dl.Reconstruction.WENO5, bound=face_bound)
        L = dl.LieDerivative(X, V, s, reference=ref)
        g = f.copy()
        g.axpy(-0.5 / N, L(f))
        return L, max(g.vec.max()[1] - f.vec.max()[1], f.vec.min()[1] - g.vec.min()[1])

    assert step(dl.FaceBound.NONE)[1] > 1e-3
    L, outside = step(bound)
    if bound == dl.FaceBound.MONOTONE:
        assert outside < 1e-13
    assert L.has_piecewise_jacobian and not L.has_exact_jacobian
    check_linear(L.piecewise_jacobian(f))
    v, h = random_form(V, seed=4), 1e-7
    up, down = f.copy(), f.copy()
    up.axpy(h, v)
    down.axpy(-h, v)
    d = L(up)
    d.axpy(-1.0, L(down))
    d.vec.scale(0.5 / h)
    want = L.piecewise_jacobian(f)(v)
    d.axpy(-1.0, want)
    assert d.norm("max") < 1e-6 * want.norm("max")


@pytest.mark.parametrize("bound", [dl.FaceBound.NONE, dl.FaceBound.MONOTONE])
def test_adjoint_fiber_with_a_reference(bound):
    # <L_u m, u> = 0 whatever the reference is, and at the reference the unlimited operator is the centered one.
    M = manifold(2, 8, stencil_width=4)
    V = M.space(2, dl.Orientation.TWISTED, dl.Bundle.cotangent(2))
    u, m, ref = random_form(V.dual_space(), 1), random_form(V, 2), random_form(V, 3)
    s = dl.ExtrusionScheme(dl.Reconstruction.WENO5, bound=bound)
    L = dl.LieDerivative(u, V, s, fiber="adjoint", reference=ref)
    Lm = L(m)
    assert abs(dl.TopologicalPairing(V)(Lm, u)) < 1e-11 * Lm.norm("max")
    d = dl.LieDerivative(u, V, s, fiber="adjoint")(m)
    d.axpy(-1.0, Lm)
    assert d.norm("max") > 1e-3 * Lm.norm("max")
    if bound == dl.FaceBound.NONE:
        at_rest = dl.LieDerivative(u, V, dl.ExtrusionScheme(), fiber="adjoint")(ref)
        r = L(ref)
        r.axpy(-1.0, at_rest)
        assert r.norm("max") < 1e-12 * at_rest.norm("max")
    check_nonlinear(L, m)
