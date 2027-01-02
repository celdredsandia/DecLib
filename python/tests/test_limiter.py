"""Bound-preserving limiters of the extrusion interior product from Python."""

import numpy as np
import pytest

import declib as dl

from test_composed import check_nonlinear
from test_contract import check_linear, manifold, random_form
from parallel import gather, owned_range


def setup(N=48):
    M = manifold(1, N, mapping=dl.GridMapping.twisted_on_primal(), stencil_width=3)
    V = M.space(1, dl.Orientation.TWISTED)
    X = M.space(0, dl.Orientation.TWISTED).zeros()
    X.vec.set(1.0)
    return M, V, X


def step_form(V, values):
    """The form of the cell averages ``values`` (one per cell of the whole 1D grid)."""
    f = V.zeros()
    f.vec.setArray(np.asarray(values, dtype=float)[owned_range(f)] / V.global_size)
    return f


def test_scheme_names_and_options():
    s = dl.ExtrusionScheme(dl.Reconstruction.WENO5, bound=dl.FaceBound.POSITIVE,
                           ratio_bounds=dl.RatioBounds.RELAXED)
    assert s.name == "extrusion-weno5-positive-ratio-relaxed"
    s = dl.ExtrusionScheme(dl.Reconstruction.WENO3, ratio_bounds=dl.RatioBounds.SMOOTH_EXTREMA)
    assert s.name == "extrusion-weno3-ratio-smooth"
    assert s.stencil_width == 3
    assert dl.ExtrusionScheme(dl.Reconstruction.WENO3).stencil_width == 2
    with pytest.raises(TypeError):
        dl.ExtrusionScheme(dl.Reconstruction.CENTERED, bound=dl.FaceBound.POSITIVE)
    with pytest.raises(ValueError):
        dl.ExtrusionScheme(dl.Reconstruction.WENO5, bound_kappa=0.5)


@pytest.mark.parametrize("ratio", list(dl.RatioBounds))
def test_bounds_and_contract(ratio):
    M, V, X = setup()
    n = V.global_size
    x = (np.arange(n) + 0.5) / n
    inside = (x > 0.3) & (x < 0.6)
    rho = step_form(V, np.where(inside, 1.0, 1e-10))
    sigma = np.where(x < 0.45, 1.0, np.where(x < 0.5, 5.0, 0.2))
    s = step_form(V, np.where(inside, 1.0, 1e-10) * sigma)
    scheme = dl.ExtrusionScheme(dl.Reconstruction.WENO5, bound=dl.FaceBound.POSITIVE, ratio_bounds=ratio)
    cr = rho.copy()
    Lr = dl.LieDerivative(X, V, scheme)
    Ls = dl.LieDerivative(X, V, scheme, carrier=cr, lower=0.2, upper=5.0)
    # Forward Euler at a quarter of the upwind CFL keeps rho >= 0 and 0.2 <= s / rho <= 5.
    dt = 0.25 / n
    kr, ks = V.zeros(), V.zeros()
    for _ in range(60):
        rho.vec.copy(cr.vec)
        Lr.apply(rho, kr)
        Ls.apply(s, ks)
        rho.axpy(-dt, kr)
        s.axpy(-dt, ks)
        r, q = gather(rho), gather(s)
        assert r.min() >= -1e-14
        assert (q - 0.2 * r).min() >= -1e-13
        assert (5.0 * r - q).min() >= -1e-13
    # A uniform ratio is transported exactly.
    s2 = cr.copy()
    s2.vec.scale(3.0)
    Lr.apply(cr, kr)
    Ls.apply(s2, ks)
    ks.axpy(-3.0, kr)
    assert ks.norm("max") < 1e-12 * kr.norm("max")
    # The frozen linearizations keep the operator contract.
    ip = dl.InteriorProduct(X.space, V, scheme, carrier=cr, lower=0.2, upper=5.0)
    check_linear(ip.linearization(X, s2))
    check_nonlinear(Ls, s2)
    assert not Ls.has_exact_jacobian


def limited(neighbourhood, **options):
    return dl.ExtrusionScheme(dl.Reconstruction.WENO5, ratio_neighbourhood=neighbourhood, **options)


def test_neighbourhood_names_and_volume_refusals():
    assert limited(dl.RatioNeighbourhood.AXIS).name == "extrusion-weno5-ratio-axis"
    assert limited(dl.RatioNeighbourhood.STAR).name == "extrusion-weno5"  # the default is not named
    assert dl.ExtrusionScheme().ratio_neighbourhood == dl.RatioNeighbourhood.STAR
    assert dl.EdgeBoundOptions().neighbourhood == dl.RatioNeighbourhood.STAR
    assert limited(dl.RatioNeighbourhood.BLOCK, stencil=dl.ExtrusionStencil.BLOCK).name == (
        "extrusion-weno5-ratio-block-block")
    M, V, X = setup()
    rho = step_form(V, np.ones(V.global_size))
    s = limited(dl.RatioNeighbourhood.STAR)
    for make in (lambda **k: dl.InteriorProduct(X.space, V, s, **k), lambda **k: dl.LieDerivative(X, V, s, **k)):
        assert make(volume=True).volume
        with pytest.raises(TypeError):
            make(volume=True, carrier=rho)
        assert make(volume=True, reference=rho).reference is rho
        with pytest.raises(TypeError):
            make(volume=True, reference=rho, reference_carrier=rho)
    with pytest.raises(TypeError):
        dl.InteriorProduct(X.space, V, dl.ExtrusionScheme(), volume=True)


@pytest.mark.parametrize("near", list(dl.RatioNeighbourhood))
def test_volume_keeps_the_range_of_the_neighbours(near):
    # A density with jumps in a constant velocity, at Courant number 1/2: every forward Euler step stays in the
    # range of the cell and its neighbours, without any global bound.
    M, V, X = setup()
    n = V.global_size
    x = (np.arange(n) + 0.5) / n
    values = np.where((x > 0.3) & (x < 0.6), 1.0, 0.2) + 0.1 * np.sin(40 * x)
    out = {}
    for volume in (True, False):
        L = dl.LieDerivative(X, V, limited(near), volume=volume)
        a, k = step_form(V, values), V.zeros()
        worst = 0.0
        for _ in range(30):
            q = gather(a) * n
            lo = np.minimum(q, np.minimum(np.roll(q, 1), np.roll(q, -1)))
            hi = np.maximum(q, np.maximum(np.roll(q, 1), np.roll(q, -1)))
            L.apply(a, k)
            a.axpy(-0.5 / n, k)
            q = gather(a) * n
            worst = max(worst, (q - hi).max(), (lo - q).max())
        assert np.isclose(gather(a).sum(), values.sum() / n, rtol=1e-13)
        out[volume] = worst
    assert out[True] < 1e-13
    assert out[False] > 1e-4


@pytest.mark.parametrize("stencil", [dl.ExtrusionStencil.PENCIL, dl.ExtrusionStencil.BLOCK])
@pytest.mark.parametrize("near", list(dl.RatioNeighbourhood))
def test_volume_in_two_dimensions(near, stencil):
    # The same on a 2D grid with a constant flux: the density stays in its range, a uniform one is steady, and
    # the operators keep their contracts.
    M = manifold(2, 12, mapping=dl.GridMapping.twisted_on_primal(), stencil_width=3)
    V, XS = M.space(2, dl.Orientation.TWISTED), M.space(1, dl.Orientation.TWISTED)
    X = XS.zeros()
    X.vec.set(1.0 / 12)  # flux densities of size 1 through faces of size 1/12
    scheme = limited(near, stencil=stencil, velocity_order=4)
    L = dl.LieDerivative(X, V, scheme, volume=True)
    a, k = random_form(V), V.zeros()
    lo, hi = gather(a).min(), gather(a).max()
    for _ in range(10):
        L.apply(a, k)
        a.axpy(-0.25 / 12, k)
        assert gather(a).min() >= lo - 1e-13 * hi
        assert gather(a).max() <= hi + 1e-13 * hi
    uniform = V.zeros()
    uniform.vec.set(3.0)
    L.apply(uniform, k)
    assert k.norm("max") < 1e-11
    check_nonlinear(L, a)
    ip = dl.InteriorProduct(XS, V, scheme, volume=True)
    check_linear(ip.linearization(X, a))


@pytest.mark.parametrize("volume", [True, False])
def test_smooth_extrema_are_not_clipped(volume):
    # Bounds widened at resolved extrema leave a wave to the scheme, where the strict local ones clip it; a front
    # stays in the range of its neighbours.
    M, V, X = setup()
    n = V.global_size
    x = (np.arange(n) + 0.5) / n
    one = step_form(V, np.ones(n))
    wave = step_form(V, 1 + 0.4 * np.sin(2 * np.pi * x + 0.31))

    def transport(bounds):
        scheme = dl.ExtrusionScheme(dl.Reconstruction.WENO5, ratio_bounds=bounds)
        return dl.LieDerivative(X, V, scheme, carrier=None if volume else one, volume=volume)

    free = transport(dl.RatioBounds.GLOBAL)(wave)
    for bounds, least, most in ((dl.RatioBounds.SMOOTH_EXTREMA, 0.0, 1e-13), (dl.RatioBounds.LOCAL, 1e-3, 1.0)):
        d = transport(bounds)(wave)
        d.axpy(-1.0, free)
        assert least <= d.norm("max") / free.norm("max") <= most
    L = transport(dl.RatioBounds.SMOOTH_EXTREMA)
    a, k = step_form(V, np.where((x > 0.3) & (x < 0.6), 1.0, 0.0)), V.zeros()
    for _ in range(30):
        L.apply(a, k)
        a.axpy(-0.25 / n, k)
        assert gather(a).min() > -1e-15
        assert gather(a).max() * n < 1 + 1e-13


@pytest.mark.parametrize("volume", [True, False])
def test_derivative_of_the_limited_transport(volume):
    # The derivative of the active branch in the density, against finite differences (the phases keep the
    # neighbours' minima and maxima from ties).
    M, V, X = setup(N=32)
    n = V.global_size
    x = (np.arange(n) + 0.5) / n
    a = step_form(V, 1 + 0.4 * np.sin(2 * np.pi * x + 0.31) + np.where(x > 0.5, 0.5, 0.0))
    rho = step_form(V, 1 + 0.2 * np.cos(2 * np.pi * x + 0.17))
    recon = dl.ReconstructionOptions(order=5, epsilon_scale=dl.EpsilonScale.FIXED, fixed_epsilon=1e-2)
    scheme = dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=recon,
                                ratio_neighbourhood=dl.RatioNeighbourhood.STAR)
    ip = dl.InteriorProduct(X.space, V, scheme, carrier=None if volume else rho, volume=volume)
    v = random_form(V)
    v.vec.scale(1.0 / n)
    J = ip.derivative_in_form(X, a)
    jv = J(v)
    h = 1e-6
    p, m = a.copy(), a.copy()
    p.axpy(h, v)
    m.axpy(-h, v)
    d = ip(X, p)
    d.axpy(-1.0, ip(X, m))
    d.vec.scale(0.5 / h)
    d.axpy(-1.0, jv)
    assert d.norm("max") < 1e-6 * jv.norm("max")
    check_linear(J)


@pytest.mark.parametrize("volume", [False, True])
def test_upwind_product_correction_is_limited(volume):
    # Above velocity order 2 the limits clip the product correction of the upwind scheme, which is then nonlinear in
    # the form: a step from random empty and full cells stays positive, and without the limits it does not.
    M = manifold(2, 16, mapping=dl.GridMapping.twisted_on_primal(), stencil_width=3)
    V, XS = M.space(2, dl.Orientation.TWISTED), M.space(1, dl.Orientation.TWISTED)
    X, a = random_form(XS, 3), random_form(V, 4)
    a.vec.setArray(np.where(a.vec.getArray() > 0, 1.0, 0.0) / V.global_size)
    dt = 0.2 / (4 * V.global_size * X.norm("max"))  # each of the four faces lets out at most a twentieth of a cell

    def smallest(scheme, **options):
        L = dl.LieDerivative(X, V, scheme, **options)
        y = a.copy()
        y.axpy(-dt, L(a))
        return L, gather(y).min() * V.global_size

    free = dl.ExtrusionScheme(dl.Reconstruction.UPWIND, velocity_order=4)
    positive = dl.ExtrusionScheme(dl.Reconstruction.UPWIND, velocity_order=4, bound=dl.FaceBound.POSITIVE)
    assert free.is_linear_in_form and not positive.is_linear_in_form
    assert dl.ExtrusionScheme(dl.Reconstruction.UPWIND, bound=dl.FaceBound.POSITIVE).is_linear_in_form
    with pytest.raises(TypeError):
        dl.lie_derivative(X, V, positive)
    L, low = smallest(free, volume=True, lower=0.0) if volume else smallest(positive)
    assert low > -1e-14
    assert smallest(free)[1] < -1e-5
    assert not L.has_exact_jacobian
    check_nonlinear(L, a)


@pytest.mark.parametrize("bounds", [dl.RatioBounds.LOCAL, dl.RatioBounds.SMOOTH_EXTREMA])
def test_volume_with_a_reference(bounds):
    # The depth of a lake over two slopes: at rest it has the face values of the reference, and a dam break on it makes no
    # new extrema beyond the neighbours' range, nor negative depths.
    M, V, X = setup()
    n = V.global_size
    x = (np.arange(n) + 0.5) / n
    bottom = 0.3 + 0.2 * np.abs(2 * x - 1)  # the depth of the reference, with extrema at two faces
    ref = step_form(V, bottom)
    scheme = dl.ExtrusionScheme(dl.Reconstruction.WENO5, ratio_bounds=bounds, ratio_relaxation=1.0)
    ip = dl.InteriorProduct(X.space, V, scheme, volume=True, lower=0.0, reference=ref)
    free = dl.InteriorProduct(X.space, V, scheme, reference=ref)
    L = dl.LieDerivative(X, V, scheme, volume=True, lower=0.0, reference=ref)
    lake = step_form(V, bottom + 0.1)
    # (The strict bounds act at the two extrema.)
    difference = np.abs(gather(ip(X, lake)) - gather(free(X, lake)))
    assert np.sort(difference)[:int(0.7 * n)].max() < 1e-14
    h = step_form(V, np.where((x > 0.2) & (x < 0.5), bottom + 0.4, 1e-6))
    rate = V.zeros()
    dt = 0.5 / n
    for _ in range(40):
        before = gather(h) * n
        L.apply(h, rate)
        h.axpy(-dt, rate)
        after = gather(h) * n
        around = [np.roll(before, s) for s in (-1, 0, 1)]
        if bounds == dl.RatioBounds.LOCAL:
            assert (after - np.max(around, axis=0)).max() < 1e-13
            assert (np.min(around, axis=0) - after).max() < 1e-13
        assert after.min() > -1e-14
    assert not L.has_exact_jacobian
    check_nonlinear(L, h)


def zero_form(V, f):
    """The 0-form with the values f(x) at the vertices x = i / n of the whole 1D grid."""
    a = V.zeros()
    a.vec.setArray(f(np.asarray(owned_range(a)) / V.global_size))
    return a


def bounded(bound, epsilon=1e-2, **options):
    recon = dl.ReconstructionOptions(order=5, epsilon_scale=dl.EpsilonScale.FIXED, fixed_epsilon=epsilon)
    return dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=recon, bound=bound, **options)


def test_zero_form_bound_options():
    s = dl.ExtrusionScheme(dl.Reconstruction.WENO5, bound=dl.FaceBound.MONOTONE)
    assert s.name == "extrusion-weno5-monotone"
    s = dl.ExtrusionScheme(dl.Reconstruction.UPWIND, bound=dl.FaceBound.SMOOTH_EXTREMA)
    assert s.name == "extrusion-upwind-monotone-smooth"
    assert s.stencil_width == 2
    # The widened bound is that of the slopes of a 0-form.
    M = manifold(2, 8, mapping=dl.GridMapping.twisted_on_primal(), stencil_width=3)
    XS = M.space(1, dl.Orientation.TWISTED)
    dl.InteriorProduct(XS, M.space(1, dl.Orientation.STRAIGHT), s)
    with pytest.raises(TypeError, match="SmoothExtrema"):
        dl.InteriorProduct(XS, M.space(2, dl.Orientation.TWISTED), s)


@pytest.mark.parametrize("bound", [dl.FaceBound.MONOTONE, dl.FaceBound.SMOOTH_EXTREMA])
def test_zero_form_keeps_its_range(bound):
    # A step function at a quarter of the grid velocity: the unlimited scheme leaves its range, the bounded ones do
    # not, and the operator keeps its contract and commutes with a shift and a scaling.
    M, _, X = setup()
    V = M.space(0, dl.Orientation.STRAIGHT)
    n = V.global_size
    step = zero_form(V, lambda x: np.where((x > 0.3) & (x < 0.6), 1.0, 0.0))

    def excess(b):
        L, a, k = dl.LieDerivative(X, V, bounded(b)), step.copy(), V.zeros()
        worst = 0.0
        for _ in range(40):
            L.apply(a, k)
            a.axpy(-0.25 / n, k)
            worst = max(worst, gather(a).max() - 1, -gather(a).min())
        return worst

    assert excess(bound) < 1e-13
    assert excess(dl.FaceBound.NONE) > 1e-4
    # A negligible epsilon: a fixed one makes the WENO weights depend on the scale of the data.
    L = dl.LieDerivative(X, V, bounded(bound, epsilon=1e-40))
    a = random_form(V)
    b = a.copy()
    b.vec.scale(-2.0)
    b.vec.shift(0.7)
    d = L(b)
    d.axpy(2.0, L(a))
    assert d.norm("max") < 1e-11 * L(a).norm("max")
    check_nonlinear(L, a)


def test_zero_form_extrema_are_not_clipped():
    M, _, X = setup()
    V = M.space(0, dl.Orientation.STRAIGHT)
    wave = zero_form(V, lambda x: np.sin(2 * np.pi * x + 0.31))
    free = dl.LieDerivative(X, V, bounded(dl.FaceBound.NONE))(wave)
    for bound, least, most in ((dl.FaceBound.SMOOTH_EXTREMA, 0.0, 1e-13), (dl.FaceBound.MONOTONE, 1e-3, 1.0)):
        d = dl.LieDerivative(X, V, bounded(bound))(wave)
        d.axpy(-1.0, free)
        assert least <= d.norm("max") / free.norm("max") <= most


@pytest.mark.parametrize("bound", [dl.FaceBound.MONOTONE, dl.FaceBound.SMOOTH_EXTREMA])
@pytest.mark.parametrize("stencil", [dl.ExtrusionStencil.PENCIL, dl.ExtrusionStencil.BLOCK])
def test_derivative_of_the_bounded_zero_form(bound, stencil):
    # The derivatives of the active branch in the 1-form and in the flux, against finite differences; the graph of
    # the transport lowers.
    M = manifold(2, 12, mapping=dl.GridMapping.twisted_on_primal(), stencil_width=3)
    V, XS = M.space(0, dl.Orientation.STRAIGHT), M.space(1, dl.Orientation.TWISTED)
    X = random_form(XS)
    X.vec.scale(0.4)
    X.vec.shift(1.0)
    scheme = bounded(bound, stencil=stencil, ratio_relaxation=0.2, velocity_order=4)
    f = random_form(V)
    a = dl.ExteriorDerivative(V)(f)
    ip = dl.InteriorProduct(XS, a.space, scheme)
    for J, at in ((ip.derivative_in_form(X, a), lambda h, v: ip(X, moved(a, h, v))),
                  (ip.piecewise_jacobian_left(X, a), lambda h, v: ip(moved(X, h, v), a))):
        v = random_form(J.domain)
        jv, h = J(v), 1e-7
        d = at(h, v)
        d.axpy(-1.0, at(-h, v))
        d.vec.scale(0.5 / h)
        d.axpy(-1.0, jv)
        assert d.norm("max") < 1e-5 * jv.norm("max")
        check_linear(J)
    e = dl.Expr.argument(V, "f")
    G = dl.ComposedOperator(dl.LieDerivative(X, V, scheme)(e), [e])
    assert "opaque" not in G.explain()


def moved(x, h, v):
    p = x.copy()
    p.axpy(h, v)
    return p
