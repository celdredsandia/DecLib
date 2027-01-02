"""Face values, neighbour extrema, and the limiters of fluxes and of the rates of 0-forms from Python."""

import numpy as np
import pytest

import declib as dl
from parallel import gather


def manifold(periodic=False, mapping=None, stencil_width=3):
    boundary = dl.Boundary.PERIODIC if periodic else dl.Boundary.GHOSTED
    T = dl.StagTopology((12, 12), (boundary, boundary), stencil_width=stencil_width)
    return dl.DiscreteManifold(T, dl.RectilinearGeometry(T), mapping or dl.GridMapping.twisted_on_primal())


def random(space, seed, low=0.0, high=1.0):
    f = space.zeros()
    lo, hi = f.vec.getOwnershipRange()
    values = np.random.default_rng(seed).uniform(low, high, f.vec.getSize())
    f.vec.setArray(values[lo:hi])
    return f


def product(a, b):
    c = a.copy()
    c.vec.pointwiseMult(a.vec, b.vec)
    return c


def ratio_to(a, b):
    c = a.copy()
    c.vec.pointwiseDivide(a.vec, b.vec)
    return c


def minus(a, b):
    c = a.copy()
    c.vec.axpy(-1.0, b.vec)
    return c


@pytest.mark.parametrize("mapping", [dl.GridMapping.straight_on_primal(), dl.GridMapping.twisted_on_primal()])
@pytest.mark.parametrize("periodic", [True, False])
def test_a_limited_step_stays_within_its_neighbours(mapping, periodic):
    V = manifold(periodic=periodic, mapping=mapping).space(2, dl.Orientation.TWISTED)
    limiter = dl.FluxLimiter(V)
    d = dl.ExteriorDerivative(limiter.fluxes)
    h0, c0 = random(V, 1, 0.5, 1.5), random(V, 2)
    a0 = product(c0, h0)
    F = random(limiter.fluxes, 3, -0.12, 0.12)
    assert minus(h0, limiter.outflow(F)).vec.min()[1] > 0
    h1 = minus(h0, d(F))
    up = dl.FaceValue(V)(c0, F)
    A = product(minus(random(limiter.fluxes, 4, -2, 3), up), F)
    low = minus(a0, d(product(up, F)))
    lower = product(dl.NeighbourExtremum(V, dl.Extremum.MINIMUM)(c0), h1)
    upper = product(dl.NeighbourExtremum(V, dl.Extremum.MAXIMUM)(c0), h1)
    assert minus(minus(low, d(A)), lower).vec.min()[1] < -1e-3
    theta = limiter.factors(low, A, lower=lower, upper=upper)
    assert 0 <= theta.vec.min()[1] and theta.vec.max()[1] <= 1
    a1 = minus(low, d(product(theta, A)))
    assert minus(a1, lower).vec.min()[1] > -1e-14
    assert minus(upper, a1).vec.min()[1] > -1e-14
    half = theta.copy()
    half.fill(0.5)
    assert limiter.factors(low, A, lower=lower, largest=half).vec.max()[1] <= 0.5


def test_face_values_are_nodes_and_functions():
    V = manifold().space(2, dl.Orientation.TWISTED)
    c, F = random(V, 5), random(V.manifold.space(1, dl.Orientation.TWISTED), 6, -1, 1)
    for r in dl.FaceReconstruction:
        op = dl.FaceValue(V, r)
        y = op(c, F)
        ec = dl.Expr.argument(V, "c")
        node = dl.ComposedOperator(op(ec, dl.Expr.parameter(F, "F")), [ec], evaluation="pernode")
        assert minus(node(c), y).norm("max") < 1e-14
    c.fill(2.0)
    for weights in (dl.WenoWeights.JIANG_SHU, dl.WenoWeights.Z):
        weno = dl.FaceValue(V, dl.FaceReconstruction.WENO, weno_order=3, weno_weights=weights)
        assert abs(weno(c, F).vec.min()[1] - 2) < 1e-13


def test_faces_take_what_flows_in():
    # A flux along x with the tracer 3 outside: what enters on one side, the cell's own value where it leaves.
    V = manifold().space(2, dl.Orientation.TWISTED)
    W = V.manifold.space(1, dl.Orientation.TWISTED)
    one = V.from_function(lambda *x: 1.0)
    one.set_exterior_values(lambda *x: 1.0)
    c = random(V, 21)
    a = product(c, one)
    a.set_exterior_values(lambda *x: 3.0)
    F = W.from_function(lambda *x: [1.0, 0.0], kind=dl.FieldKind.N_MINUS_ONE_FORM)
    for r in dl.FaceReconstruction:
        if r is dl.FaceReconstruction.CENTERED:
            continue
        kwargs = {"slope_limiter": dl.SlopeLimiter.KOREN} if r is dl.FaceReconstruction.LIMITED else {}
        y = dl.FaceValue(V, r, inflow=True, **kwargs)(c, F, a, one)
        inside = dl.FaceValue(V, r, **kwargs)(c, F)
        changed = gather(minus(y, inside))
        assert np.count_nonzero(np.abs(changed) > 1e-12) == 12
        assert abs(y.vec.max()[1] - 3) < 1e-13
    most = dl.NeighbourExtremum(V, dl.Extremum.MAXIMUM, inflow=True)(c, F, a, one)
    assert np.count_nonzero(np.abs(gather(most) - 3) < 1e-13) == 12
    # The smooth cutoff of TENO has a derivative of its weights.
    ec = dl.Expr.argument(V, "c")
    smooth = dl.FaceValue(V, dl.FaceReconstruction.TENO, teno_cutoff_kind=dl.TenoCutoff.SMOOTH, teno_epsilon=1e-4)
    node = dl.ComposedOperator(smooth(ec, dl.Expr.parameter(F)), [ec], evaluation="pernode")
    v, h = random(V, 22, -1, 1), 1e-6
    dy = node.jacobian(c, kind=dl.Linearization.PIECEWISE)(v)
    ends = []
    for t in (h, -h):
        moved = c.copy()
        moved.vec.axpy(t, v.vec)
        ends.append(node(moved))
    slope = minus(*ends)
    slope.vec.scale(0.5 / h)
    assert minus(slope, dy).norm("max") < 1e-4 * dy.norm("max")


@pytest.mark.parametrize("mapping", [dl.GridMapping.straight_on_primal(), dl.GridMapping.twisted_on_primal()])
def test_fluxes_and_sources_share_what_a_cell_holds(mapping):
    # Three times the Courant number, and a loss far beyond what is there, in one graph.
    V = manifold(periodic=True, mapping=mapping).space(2, dl.Orientation.TWISTED)
    limiter = dl.FluxLimiter(V)
    W = limiter.fluxes
    P = V.manifold.space(0, dl.Orientation.TWISTED)
    mu, sigma, E = random(V, 11, 1.0, 1.4), random(V, 12), random(V, 13, 0, 50)
    G = dl.ExteriorDerivative(P)(random(P, 14, -1, 1))
    out = limiter.outflow(G)
    out.vec.pointwiseDivide(out.vec, mu.vec)
    dt = 3 / out.vec.max()[1]
    m = dl.DonorCellFlux(V).substeps_needed(G, dt, mu)
    assert m == 3 == dl.DonorCellFlux(V, m).substeps
    d = dl.ExteriorDerivative(W)
    a, em, eG, eE = (dl.Expr.argument(S, n) for S, n in ((V, "a"), (V, "mu"), (W, "G"), (V, "E")))
    t = dl.Expr.argument(dl.GlobalSpace(V.manifold, 1), "dt")
    step = dl.component(t, 0)
    donor = dl.DonorCellFlux(V, m)
    state = a - step * d(donor(a, t, eG, em))
    r = limiter.limit(state, step * eG, lower=dl.Expr.parameter(V.zeros(), "0"), losses=step * eE)
    assert r.gains is None
    N = dl.ComposedOperator([state - d(r.flux) - r.losses, r.losses, r.loss_factors, donor.face_value(a, t, eG, em)],
                            [a, em, eG, eE, t], evaluation="pernode")
    x = [product(sigma, mu), mu, G, E, t.space.form([dt])]
    after, lost, share, face = N(*x)
    assert after.vec.min()[1] > -1e-13
    assert lost.vec.max()[1] > 0 and 0 <= share.vec.min()[1] and share.vec.max()[1] < 1
    assert 0 <= face.vec.min()[1] and face.vec.max()[1] <= 1 + 1e-13
    # The derivative in the time step against a central difference.
    gentle = random(V, 15, 0, 0.2 / dt)  # some cells are limited, others are not
    loss = dl.ComposedOperator(limiter.limit(dl.Expr.parameter(sigma), step * dl.Expr.parameter(G), lower=dl.Expr.parameter(V.zeros()),
                                             losses=step * dl.Expr.parameter(gentle)).losses, [t], evaluation="pernode")
    slope = loss.jacobian(x[4], kind=dl.Linearization.PIECEWISE)(t.space.form([1.0]))
    h = 1e-6 * dt
    diff = minus(loss(t.space.form([dt + h])), loss(t.space.form([dt - h])))
    diff.vec.scale(1 / (2 * h))
    assert slope.norm("max") > 1e-3
    assert minus(diff, slope).norm("max") < 1e-4 * slope.norm("max")


def test_refusals():
    M = manifold(stencil_width=1)
    V = M.space(2, dl.Orientation.TWISTED)
    with pytest.raises(TypeError, match="stencil width"):
        dl.FaceValue(V, dl.FaceReconstruction.WENO)
    with pytest.raises(TypeError, match="cutoff"):
        dl.FaceValue(manifold().space(2, dl.Orientation.TWISTED), dl.FaceReconstruction.TENO, teno_cutoff=2)
    with pytest.raises(TypeError, match="densities"):
        dl.FluxLimiter(M.space(1, dl.Orientation.TWISTED))
    with pytest.raises(TypeError, match="densities"):
        dl.NeighbourExtremum(M.space(0, dl.Orientation.STRAIGHT), dl.Extremum.MINIMUM)
    limiter = dl.FluxLimiter(V)
    with pytest.raises(TypeError, match="the flux"):
        limiter.factors(V.zeros(), V.zeros())
    with pytest.raises(TypeError, match="the loss"):
        F = dl.Expr.argument(limiter.fluxes, "F")
        limiter.limit(dl.Expr.argument(V, "a"), F, losses=F)
    with pytest.raises(TypeError, match="substep"):
        dl.DonorCellFlux(V, 0)


def transport(M, courant=0.9):
    """A discontinuous density, a flow without divergence, its upwind and WENO fluxes and a stable step."""
    V, W = M.space(2, dl.Orientation.TWISTED), M.space(1, dl.Orientation.TWISTED)
    c = random(V, 7, 0.4, 1.6)
    volume = V.from_function(lambda *x: 1.0)
    X = dl.ExteriorDerivative(M.space(0, dl.Orientation.TWISTED))(random(M.space(0, dl.Orientation.TWISTED), 8, -1, 1))
    low, high = product(dl.FaceValue(V)(c, X), X), product(dl.FaceValue(V, dl.FaceReconstruction.WENO)(c, X), X)
    out = dl.FluxLimiter(V).outflow(X)
    out.vec.pointwiseDivide(out.vec, volume.vec)
    return c, volume, product(c, volume), X, low, high, courant / out.vec.max()[1]


@pytest.mark.parametrize("mapping", [dl.GridMapping.straight_on_primal(), dl.GridMapping.twisted_on_primal()])
@pytest.mark.parametrize("periodic", [True, False])
def test_a_limited_flux_keeps_the_local_range(mapping, periodic):
    M = manifold(periodic=periodic, mapping=mapping)
    c, volume, alpha, X, low, high, dt = transport(M)
    limited = dl.LimitedFlux(c.space)
    d = dl.ExteriorDerivative(limited.fluxes)

    def values(flux):
        after = minus(alpha, d(flux) * dt)
        after.vec.pointwiseDivide(after.vec, volume.vec)
        return after

    lo, hi = (dl.NeighbourExtremum(c.space, w)(c) for w in dl.Extremum)
    after = values(limited(alpha, low, high, dt))
    assert minus(after, lo).vec.min()[1] > -1e-13
    assert minus(hi, after).vec.min()[1] > -1e-13
    assert min(minus(values(high), lo).vec.min()[1], minus(hi, values(high)).vec.min()[1]) < -1e-3
    theta = limited.blend(alpha, low, high, dt)
    assert 0 <= theta.vec.min()[1] < 0.9 and theta.vec.max()[1] <= 1
    blended = low.copy()
    blended.vec.axpy(1.0, product(theta, minus(high, low)).vec)
    assert minus(blended, limited(alpha, low, high, dt)).norm("max") < 1e-14
    # Wider bounds limit less.
    wide = dl.LimitedFlux(c.space, bounds=dl.RatioBounds.GLOBAL, lower=-9.0, upper=9.0)
    assert wide.blend(alpha, low, high, dt).vec.min()[1] == 1


def test_a_limited_flux_is_a_differentiable_node():
    M = manifold(periodic=True)
    c, _, alpha, X, low, high, dt = transport(M)
    limited = dl.LimitedFlux(c.space, bounds=dl.RatioBounds.SMOOTH_EXTREMA, neighbourhood=dl.RatioNeighbourhood.BLOCK)
    a, L, H = dl.Expr.argument(c.space, "a"), dl.Expr.argument(limited.fluxes, "L"), dl.Expr.argument(limited.fluxes, "H")
    t = dl.Expr.argument(limited.steps, "dt")
    G = dl.ComposedOperator([limited(a, L, H, t), limited.blend(a, L, H, t)], [a, L, H, t], evaluation="pernode")
    x = [alpha, low, high, limited.steps.form([dt])]
    y, theta = G(*x)
    assert minus(y, limited(alpha, low, high, dt)).norm("max") < 1e-14
    assert minus(theta, limited.blend(alpha, low, high, dt)).norm("max") < 1e-14
    # A number and a scalar expression as the step give the same node.
    for step in (dt, dl.component(t, 0)):
        N = dl.ComposedOperator(limited(a, L, H, step), [a, L, H, t], evaluation="pernode")
        assert minus(N(*x), y).norm("max") < 1e-14
    # The derivative in the time step against a central difference.
    strict = dl.LimitedFlux(c.space)
    N = dl.ComposedOperator(strict(dl.Expr.parameter(alpha), dl.Expr.parameter(low), dl.Expr.parameter(high), t), [t],
                            evaluation="pernode")
    J = N.jacobian(x[3], kind=dl.Linearization.PIECEWISE)
    slope = J(limited.steps.form([1.0]))
    h = 1e-6 * dt
    diff = minus(N(limited.steps.form([dt + h])), N(limited.steps.form([dt - h])))
    diff.vec.scale(1 / (2 * h))
    assert slope.norm("max") > 1e-3
    assert minus(diff, slope).norm("max") < 1e-4 * slope.norm("max")


def test_factors_as_a_node():
    V = manifold().space(2, dl.Orientation.TWISTED)
    limiter = dl.FluxLimiter(V)
    state, A = random(V, 9), random(limiter.fluxes, 10, -1, 1)
    lower = state.copy()
    lower.vec.shift(-0.1)
    a = dl.Expr.argument(V, "a")
    G = dl.ComposedOperator(limiter.factors(a, dl.Expr.parameter(A), lower=dl.Expr.parameter(lower)), [a],
                            evaluation="pernode")
    assert minus(G(state), limiter.factors(state, A, lower=lower)).norm("max") == 0


def test_limited_flux_refusals():
    V = manifold(stencil_width=1).space(2, dl.Orientation.TWISTED)
    with pytest.raises(TypeError, match="Star or Block"):
        dl.LimitedFlux(V, neighbourhood=dl.RatioNeighbourhood.AXIS)
    with pytest.raises(TypeError, match="finite"):
        dl.LimitedFlux(V, bounds=dl.RatioBounds.GLOBAL)
    with pytest.raises(TypeError, match="stencil width"):
        dl.LimitedFlux(V, bounds=dl.RatioBounds.RELAXED)


def test_a_tracer_is_limited_with_its_mass_flux():
    V = manifold(periodic=True).space(2, dl.Orientation.TWISTED)
    limited, d = dl.LimitedFlux(V), dl.ExteriorDerivative(V.manifold.space(1, dl.Orientation.TWISTED))
    volume = V.from_function(lambda *x: 1.0)
    G = random(limited.fluxes, 11, -1, 1)
    sigma = random(V, 12, 1, 2)
    up = product(dl.FaceValue(V)(sigma, G), G)
    high = product(random(limited.fluxes, 13, 0, 3), G)
    lo, hi = (dl.NeighbourExtremum(V, w)(sigma) for w in dl.Extremum)
    for mass in (None, product(volume, random(V, 14, 0.5, 1.5))):
        mu = volume if mass is None else mass
        out = dl.FluxLimiter(V).outflow(G)
        out.vec.pointwiseDivide(out.vec, mu.vec)
        dt = 0.95 / out.vec.max()[1]
        q = product(sigma, mu)

        def ratio(flux):
            after = minus(q, d(flux) * dt)
            after.vec.pointwiseDivide(after.vec, minus(mu, d(G) * dt).vec)
            return after

        flux = limited(q, up, high, dt, carrier_flux=G, carrier=mass)
        assert minus(ratio(flux), lo).vec.min()[1] > -1e-12
        assert minus(hi, ratio(flux)).vec.min()[1] > -1e-12
        assert min(minus(ratio(high), lo).vec.min()[1], minus(hi, ratio(high)).vec.min()[1]) < -1e-2
        # The same in a graph, with every form an expression.
        P = dl.Expr.parameter
        a = dl.Expr.argument(V, "q")
        moving = {"carrier_flux": P(G)} | ({} if mass is None else {"carrier": P(mass)})
        for method, y in ((limited, flux), (limited.blend, limited.blend(q, up, high, dt, G, mass))):
            node = dl.ComposedOperator(method(a, P(up), P(high), dt, **moving), [a], evaluation="pernode")
            assert minus(node(q), y).norm("max") < 1e-14
    with pytest.raises(TypeError, match="its flux"):
        limited(q, up, high, dt, carrier=mu)


def test_the_lie_derivative_with_a_flux_limiter():
    V = manifold(periodic=True, stencil_width=4).space(2, dl.Orientation.TWISTED)
    W = V.manifold.space(1, dl.Orientation.TWISTED)
    volume = V.from_function(lambda *x: 1.0)
    X = random(W, 21, -1, 1)
    alpha = product(random(V, 22, 1, 2), volume)
    d, weno = dl.ExteriorDerivative(W), dl.ExtrusionScheme(dl.Reconstruction.WENO5)
    out = dl.FluxLimiter(V).outflow(X)
    out.vec.pointwiseDivide(out.vec, volume.vec)
    dt = 0.9 / out.vec.max()[1]
    lo, hi = (dl.NeighbourExtremum(V, w)(ratio_to(alpha, volume)) for w in dl.Extremum)
    after = minus(volume, d(X) * dt)

    def violation(L):
        c = ratio_to(minus(alpha, L(alpha) * dt), after)
        return -min(minus(c, lo).vec.min()[1], minus(hi, c).vec.min()[1])

    limited = dl.LimitedFlux(V, passes=2)
    L = dl.LieDerivative(X, V, weno, flux_limiter=limited, time_step=dt)
    assert violation(dl.LieDerivative(X, V, weno)) > 1e-2
    assert violation(L) < 1e-12
    y, step = L(alpha), L.time_step
    assert limited.steps.values(step) == [dt]
    # Held by reference: a smaller step leaves more room.
    step.fill(0.1 * dt)
    assert minus(L(alpha), y).norm("max") > 1e-6
    step.fill(dt)
    assert minus(L(alpha), y).norm("max") < 1e-13
    # The derivative in the vector field gives the value back at X.
    assert minus(L.vector_field_jacobian(alpha)(X), y).norm("max") < 1e-10 * y.norm("max")
    assert not L.has_exact_jacobian and L.differentiability() is dl.DerivativeQuality.PIECEWISE
    with pytest.raises(TypeError, match="time_step"):
        dl.LieDerivative(X, V, weno, flux_limiter=limited)
    with pytest.raises(TypeError, match="flux_limiter"):
        dl.LieDerivative(X, V, weno, time_step=step)
    with pytest.raises(TypeError, match="prelimiter|pass"):
        dl.LimitedFlux(V, passes=0)


def star_range(f):
    """The smallest and the largest value of a 0-form on a periodic 2D grid over every point and its four neighbours."""
    q = gather(f)
    n = round(q.size**0.5)
    q = q.reshape(n, n)
    around = [q] + [np.roll(q, k, a) for k in (-1, 1) for a in (0, 1)]
    return np.minimum.reduce(around).ravel(), np.maximum.reduce(around).ravel()


def test_a_limited_rate_keeps_the_range_of_a_0_form():
    V = manifold(periodic=True, stencil_width=4).space(0, dl.Orientation.STRAIGHT)
    f, rate = random(V, 31), random(V, 32, -40, 40)
    dt, limited = 0.1, dl.LimitedRate(V)
    R = limited(f, rate, dt)
    if f.vec.comm.size == 1:  # the order of the values is that of the grid
        lo, hi = star_range(f)
        want = np.clip(gather(rate), (gather(f) - hi) / dt, (gather(f) - lo) / dt)
        assert np.allclose(gather(R), want, rtol=0, atol=1e-12)
    assert minus(R, rate).norm("max") > 1
    bounded = dl.LimitedRate(V, bounds=dl.RatioBounds.GLOBAL, lower=-0.5)
    assert minus(f, bounded(f, rate, dt) * dt).vec.min()[1] >= min(-0.5, f.vec.min()[1]) - 1e-13
    # In a graph: the same values, and derivatives in the 0-form, the rate and the step.
    a, r, t = dl.Expr.argument(V, "f"), dl.Expr.argument(V, "rate"), dl.Expr.argument(limited.steps, "dt")
    G = dl.ComposedOperator(limited(a, r, t), [a, r, t])
    theta = dl.ComposedOperator(limited.factors(a, r, t), [a, r, t])
    step = limited.steps.form([dt])
    assert minus(G(f, rate, step), R).norm("max") < 1e-13 * R.norm("max")
    assert -1e-15 <= theta(f, rate, step).vec.min()[1] and theta(f, rate, step).vec.max()[1] <= 1
    with pytest.raises(TypeError, match="both or none"):
        limited(a, r, t, entering=(a, None))
    with pytest.raises(TypeError, match="its rate"):
        limited(a, r, t, reference=a)
    with pytest.raises(TypeError, match="expressions"):
        limited(f, rate, dt, reference=f)
    with pytest.raises(TypeError, match="0-forms"):
        dl.LimitedRate(V.manifold.space(1, dl.Orientation.STRAIGHT))


@pytest.mark.parametrize("bounds", [dl.RatioBounds.LOCAL, dl.RatioBounds.SMOOTH_EXTREMA])
def test_the_lie_derivative_with_a_rate_limiter(bounds):
    V = manifold(periodic=True, stencil_width=4).space(0, dl.Orientation.STRAIGHT)
    X = random(V.manifold.space(1, dl.Orientation.TWISTED), 33, -1, 1)
    f, weno = random(V, 34), dl.ExtrusionScheme(dl.Reconstruction.WENO5)
    limiter, dt = dl.LimitedRate(V, bounds=bounds), 0.01
    L, free = dl.LieDerivative(X, V, weno, rate_limiter=limiter, time_step=dt), dl.LieDerivative(X, V, weno)
    R = free(f)
    assert L.rate_limiter is limiter
    assert minus(L(f), limiter(f, R, dt)).norm("max") < 1e-12 * R.norm("max")
    assert minus(L(f), R).norm("max") > 1e-3 * R.norm("max")
    L.time_step.fill(0.1 * dt)  # held by reference: a smaller step leaves more room
    assert minus(L(f), limiter(f, R, 0.1 * dt)).norm("max") < 1e-12 * R.norm("max")
    assert minus(L(f), limiter(f, R, dt)).norm("max") > 1e-3 * R.norm("max")
    L.time_step.fill(dt)
    assert not L.has_exact_jacobian and L.differentiability() is dl.DerivativeQuality.PIECEWISE
    v, h = random(V, 35), 1e-7
    a, b = f.copy(), f.copy()
    a.axpy(h, v)
    b.axpy(-h, v)
    Jv = L.piecewise_jacobian(f)(v)
    assert minus(minus(L(a), L(b)) * (0.5 / h), Jv).norm("max") < 1e-5 * Jv.norm("max")
    with pytest.raises(TypeError, match="time_step"):
        dl.LieDerivative(X, V, weno, rate_limiter=limiter)


def test_cells_cut_by_open_walls_keep_their_range():
    V = manifold(mapping=dl.GridMapping.straight_on_primal(), stencil_width=4).space(2, dl.Orientation.TWISTED)
    W = V.manifold.space(1, dl.Orientation.TWISTED)
    P, d = dl.Expr.parameter, dl.ExteriorDerivative(W)
    X = W.from_vector_field(lambda x, y: (1.0 + 0.3 * y, 0.6 - 0.2 * x), dl.FieldKind.N_MINUS_ONE_FORM)
    volume = V.from_function(lambda *x: 1.0)
    alpha = product(random(V, 31, 1, 2), volume)
    alpha.set_exterior_values(lambda x, y: 1.5 + 0.4 * np.sin(9 * x + 7 * y))
    centered = dl.InteriorProduct(X.space, V, dl.ExtrusionScheme(dl.Reconstruction.CENTERED))
    a, x = dl.Expr.argument(V, "a"), P(X)
    high = centered(x, a)
    walls = dl.WallFlux(V)
    passing = walls.fluxes(x, a, high)
    assert walls.axes == passing.axes == [0, 1] and len(passing.high) == len(passing.carrier) == 2

    def operator(e):
        return dl.ComposedOperator(e, [a], evaluation="pernode")

    # The fluxes through the walls close the Lie derivative.
    L = dl.LieDerivative(X, V, dl.ExtrusionScheme(dl.Reconstruction.CENTERED))
    open_walls = operator(d(high) + sum(walls(x, a, high)[1:], walls(x, a, high)[0]))
    assert minus(open_walls(alpha), L(alpha)).norm("max") < 1e-12 * L(alpha).norm("max")
    # The volume that goes with them, and the limited steps that keep the ratio to it between 1 and 2.
    dt = 0.2 / 12
    G = d(x) + sum(walls.volume(x, a)[1:], walls.volume(x, a)[0])
    after = minus(volume, operator(G + 0.0 * a)(alpha) * dt)

    def outside(rate):
        r = minus(alpha, rate(alpha) * dt)
        r.vec.pointwiseDivide(r.vec, after.vec)
        return max(1.0 - r.vec.min()[1], r.vec.max()[1] - 2.0)

    ratio = dl.RatioLimitedFlux(V, bounds=dl.RatioBounds.GLOBAL, lower=1.0, upper=2.0)(a, high, x, walls=passing)
    low = dl.InteriorProduct(X.space, V, dl.ExtrusionScheme(dl.Reconstruction.UPWIND))(x, a)
    limiter = dl.LimitedFlux(V, bounds=dl.RatioBounds.GLOBAL, lower=1.0, upper=2.0)
    step = limiter(a, low, high, dt, carrier_flux=x, walls=passing)
    for limited in (ratio, step):
        assert isinstance(limited, dl.LimitedFluxes)
        assert outside(operator(d(limited.flux) + limited.walls)) < 1e-12
    theta = limiter.blend(a, low, high, dt, carrier_flux=x, walls=passing)
    assert -1e-15 < operator(theta.walls)(alpha).vec.min()[1] and operator(theta.flux)(alpha).vec.max()[1] < 1 + 1e-15
    with pytest.raises(TypeError, match="expressions"):
        limiter(alpha, X, X, dt, walls=passing)
    with pytest.raises(TypeError, match="its flux"):
        walls.fluxes(x, a, high, carrier=a)
    with pytest.raises(TypeError):
        dl.WallFlux(manifold(periodic=True).space(2, dl.Orientation.TWISTED))


def test_ratio_limited_flux_is_the_mixing_ratio_of_the_extrusion():
    V = manifold(periodic=True).space(2, dl.Orientation.TWISTED)
    W = V.manifold.space(1, dl.Orientation.TWISTED)
    P = dl.Expr.parameter
    X, mass = random(W, 41, -1, 1), random(V, 42, 1, 2)
    alpha = product(random(V, 43), mass)
    for near in dl.RatioNeighbourhood:
        weno = dl.ExtrusionScheme(dl.Reconstruction.WENO5, ratio_neighbourhood=near)
        free = dl.InteriorProduct(W, V, weno)
        a = dl.Expr.argument(V, "a")
        limited = dl.RatioLimitedFlux(V, neighbourhood=near)(a, free(P(X), a), free(P(X), P(mass)), P(mass))
        got = dl.ComposedOperator(limited, [a], evaluation="pernode")(alpha)
        want = dl.InteriorProduct(W, V, weno, carrier=mass)(X, alpha)
        assert minus(got, want).norm("max") < 1e-12 * want.norm("max")
        assert minus(got, free(X, alpha)).norm("max") > 1e-3 * want.norm("max")


def test_the_deviation_from_a_reference_keeps_its_range():
    V = manifold(stencil_width=4).space(2, dl.Orientation.TWISTED)
    W = V.manifold.space(1, dl.Orientation.TWISTED)
    P, d = dl.Expr.parameter, dl.ExteriorDerivative(W)
    X = W.from_vector_field(lambda x, y: (1.0 + 0.3 * y, 0.6 - 0.2 * x), dl.FieldKind.N_MINUS_ONE_FORM)
    volume = V.from_function(lambda *x: 1.0)
    out = dl.FluxLimiter(V).outflow(X)
    out.vec.pointwiseDivide(out.vec, volume.vec)
    dt = 0.9 / out.vec.max()[1]

    def profile(x, y):
        return 1.0 + 3.0 * y * y

    ref = V.from_function(profile)
    ref.set_exterior_values(profile)
    weno = dl.ExtrusionScheme(dl.Reconstruction.WENO5)
    limited = dl.LimitedFlux(V)
    # The reference alone moves as without a limiter, which would clip its profile next to the walls.
    plain = dl.LieDerivative(X, V, weno, reference=ref)
    L = dl.LieDerivative(X, V, weno, reference=ref, flux_limiter=limited, time_step=dt)
    assert minus(L(ref), plain(ref)).norm("max") < 1e-13 * plain(ref).norm("max")
    without = dl.LieDerivative(X, V, weno, flux_limiter=limited, time_step=dt)
    assert minus(without(ref), dl.LieDerivative(X, V, weno)(ref)).norm("max") > 1e-4 * plain(ref).norm("max")

    # The same limiter in a graph: the deviation after the step stays in its range, 0 to 1, the exterior value 0 included.
    alpha = ref.copy()
    alpha.vec.axpy(1.0, product(random(V, 51), volume).vec)
    alpha.set_exterior_values(profile)
    a = dl.Expr.argument(V, "a")
    balanced = dl.InteriorProduct(W, V, dl.ExtrusionScheme(dl.Reconstruction.CENTERED))(P(X), P(ref))
    high = dl.InteriorProduct(W, V, weno, reference=ref)(P(X), a)
    low = dl.InteriorProduct(W, V, dl.ExtrusionScheme(dl.Reconstruction.UPWIND), reference=ref)(P(X), a)
    state = {"reference": P(ref), "reference_flux": balanced}
    after = minus(volume, d(X) * dt)

    def outside(flux):
        rate = dl.ComposedOperator(d(flux - balanced), [a], evaluation="pernode")
        r = ratio_to(minus(minus(alpha, ref), rate(alpha) * dt), after)
        return max(-r.vec.min()[1], r.vec.max()[1] - 1.0)

    flux = limited(a, low, high, dt, carrier_flux=P(X), **state)
    theta = dl.ComposedOperator(limited.blend(a, low, high, dt, carrier_flux=P(X), **state), [a], evaluation="pernode")
    assert outside(high) > 1e-3
    assert outside(flux) < 1e-11
    assert 0.0 <= theta(alpha).vec.min()[1] and theta(alpha).vec.max()[1] <= 1.0
    with pytest.raises(TypeError, match="needs its flux"):
        limited(a, low, high, dt, reference=P(ref))
    with pytest.raises(TypeError, match="expressions"):
        limited(alpha, X, X, dt, reference=ref, reference_flux=X)


def test_deviations_from_a_reference_in_cells_cut_by_open_walls():
    V = manifold(mapping=dl.GridMapping.straight_on_primal(), stencil_width=4).space(2, dl.Orientation.TWISTED)
    W = V.manifold.space(1, dl.Orientation.TWISTED)
    P, d = dl.Expr.parameter, dl.ExteriorDerivative(W)
    X = W.from_vector_field(lambda x, y: (1.0 + 0.3 * y, 0.6 - 0.2 * x), dl.FieldKind.N_MINUS_ONE_FORM)
    volume = V.from_function(lambda *x: 1.0)
    dt = 0.2 / 12

    def profile(x, y):
        return 1.0 + 3.0 * y * y

    ref = V.from_function(profile)
    ref.set_exterior_values(profile)
    alpha = ref.copy()
    alpha.vec.axpy(1.0, product(random(V, 71), volume).vec)
    alpha.set_exterior_values(lambda x, y: profile(x, y) + 0.5)
    weno = dl.ExtrusionScheme(dl.Reconstruction.WENO5)
    limited = dl.LimitedFlux(V)
    plain = dl.LieDerivative(X, V, weno, reference=ref)
    L = dl.LieDerivative(X, V, weno, reference=ref, flux_limiter=limited, time_step=dt)
    assert minus(L(ref), plain(ref)).norm("max") < 1e-13 * plain(ref).norm("max")

    # The limiter in a graph: the deviation after the step stays in its range, 0 to 1, of the density without a limiter not.
    walls = dl.WallFlux(V)
    a, x = dl.Expr.argument(V, "a"), P(X)
    balanced = dl.InteriorProduct(W, V, dl.ExtrusionScheme(dl.Reconstruction.CENTERED))(x, P(ref))
    high = dl.InteriorProduct(W, V, weno, reference=ref)(x, a)
    inverse = V.from_function(lambda *x: 1.0)
    inverse.vec.reciprocal()
    ratio = dl.valuewise.multiply(a - P(ref), P(inverse))
    low = balanced + dl.valuewise.multiply(x, dl.FaceValue(V)(ratio, x))
    passing = walls.fluxes(x, a, high)
    state = {"walls": passing, "reference": P(ref), "reference_flux": balanced,
             "reference_walls": walls.reference(x, a, P(ref), balanced, passing)}

    def operator(e):
        return dl.ComposedOperator(e, [a], evaluation="pernode")

    flux = limited(a, low, high, dt, carrier_flux=x, **state)
    assert isinstance(flux, dl.LimitedFluxes)
    assert minus(operator(d(flux.flux) + flux.walls)(alpha), L(alpha)).norm("max") < 1e-11 * L(alpha).norm("max")
    after = minus(volume, operator(d(x) + sum(walls.volume(x, a)[1:], walls.volume(x, a)[0]) + 0.0 * a)(alpha) * dt)

    def outside(rate):
        r = ratio_to(minus(minus(alpha, ref), minus(rate(alpha), plain(ref)) * dt), after)
        return max(-r.vec.min()[1], r.vec.max()[1] - 1.0)

    assert outside(L) < 1e-11
    assert outside(plain) > 1e-4
    theta = limited.blend(a, low, high, dt, carrier_flux=x, **state)
    assert -1e-15 < operator(theta.walls)(alpha).vec.min()[1] and operator(theta.flux)(alpha).vec.max()[1] < 1 + 1e-15
    with pytest.raises(TypeError, match="reference_walls"):
        limited(a, low, high, dt, walls=passing, reference=P(ref), reference_flux=balanced)

    # The other limits: ratios to a mass with a ratio reference, and a density that stays positive.
    mass = V.from_function(lambda *x: 1.0)
    mass.set_exterior_values(lambda *x: 1.0)
    free = dl.LieDerivative(X, V, weno, carrier=mass, reference=ref, reference_carrier=mass)
    bounded = dl.LieDerivative(X, V, weno, carrier=mass, lower=0.0, reference=ref, reference_carrier=mass)
    assert minus(free(alpha), plain(alpha)).norm("max") < 1e-11 * plain(alpha).norm("max")
    assert minus(bounded(alpha), free(alpha)).norm("max") > 1e-4 * free(alpha).norm("max")
    positive = dl.ExtrusionScheme(dl.Reconstruction.WENO5, bound=dl.FaceBound.POSITIVE, bound_kappa=4.0)
    kept = dl.LieDerivative(X, V, positive, reference=ref)
    assert minus(kept(alpha), plain(alpha)).norm("max") < 1e-11 * plain(alpha).norm("max")
    inside = dl.InteriorProduct(W, V, positive, reference=ref)(X, alpha)
    assert minus(inside, dl.InteriorProduct(W, V, weno, reference=ref)(X, alpha)).norm("max") < 1e-12 * inside.norm("max")

    # The centered face values, supplied: of the density, and as ratios to a mass whose face values stay positive.
    unit = W.zeros()
    unit.vec.set(1.0)
    centered = dl.InteriorProduct(W, V, dl.ExtrusionScheme(dl.Reconstruction.CENTERED))
    faces = centered(unit, ref)
    faces.vec.pointwiseDivide(faces.vec, centered(unit, mass).vec)
    supplied = dl.LieDerivative(X, V, weno, reference=ref, reference_face_values=faces)
    assert minus(supplied(alpha), plain(alpha)).norm("max") < 1e-11 * plain(alpha).norm("max")
    both = dl.LieDerivative(X, V, positive, carrier=mass, lower=0.0, reference=ref, reference_carrier=mass,
                            reference_face_values=faces)
    assert minus(both(alpha), bounded(alpha)).norm("max") < 1e-11 * bounded(alpha).norm("max")


def test_interior_products_limit_ratios_in_cells_cut_by_walls():
    # The interior product with the volume as the carrier is the flux inside of the Lie derivative, whose rate adds what
    # passes the walls: the two agree in every cell that no wall cuts.
    V = manifold(mapping=dl.GridMapping.straight_on_primal(), stencil_width=4).space(2, dl.Orientation.TWISTED)
    W = V.manifold.space(1, dl.Orientation.TWISTED)
    X = W.from_vector_field(lambda x, y: (1.0 + 0.3 * y, 0.6 - 0.2 * x), dl.FieldKind.N_MINUS_ONE_FORM)
    alpha = product(random(V, 61, 1, 2), V.from_function(lambda *x: 1.0))
    alpha.set_exterior_values(lambda x, y: 1.5 + 0.4 * np.sin(9 * x + 7 * y))
    weno = dl.ExtrusionScheme(dl.Reconstruction.WENO5)
    flux = dl.InteriorProduct(W, V, weno, volume=True)(X, alpha)
    rate = dl.LieDerivative(X, V, weno, volume=True)(alpha)
    # A form that is 1 inside: d of ones of the fluxes vanishes there, the cut cells hold half the volume.
    volume = V.from_function(lambda *x: 1.0)
    whole = volume.copy()
    whole.vec.setArray((volume.vec.getArray(readonly=True) > 0.75 / 12**2).astype(float))
    gap = minus(rate, dl.ExteriorDerivative(W)(flux))
    assert product(gap, whole).norm("max") < 1e-13 * rate.norm("max")
    assert gap.norm("max") > 1e-3 * rate.norm("max")
    unlimited = dl.InteriorProduct(W, V, weno)(X, alpha)
    assert minus(flux, unlimited).norm("max") > 1e-4 * flux.norm("max")
