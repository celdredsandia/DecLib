"""Natural boundary data and exterior values (inflow data) as differentiable inputs from Python.

Mirrors the C++ DataParts tests: the non-diagonal Hodge stars, the cups and the TRiSK
operators take natural data through :func:`declib.with_boundary_values`; the interior
product, the Lie derivative and :class:`declib.SkewLieDerivative` (with
:func:`declib.impose_inflow`) take inflow data through :func:`declib.with_exterior_values`.
Each check builds the tangent and adjoint graphs of an output in its leaves and tests that
they are dual with the data parts, that the output reads the data, and the Taylor remainders.
"""

import math

import pytest
from petsc4py import PETSc

import declib as dl

from test_contract import random_form

L = dl.Linearization


def box(n, N, mapping, stencil_width=3):
    topo = dl.StagTopology((N,) * n, boundary=dl.Boundary.NONE, stencil_width=stencil_width)
    return dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo), mapping)


def hosted(M, k, primal):
    """The space of k-forms hosted on the primal (or dual) complex."""
    for o in (dl.Orientation.STRAIGHT, dl.Orientation.TWISTED):
        V = M.space(k, o)
        if (V.complex == dl.Complex.PRIMAL) == primal:
            return V
    raise AssertionError("no such space")


def full_dot(a, b):
    """The product of the full vectors: owned values and data parts."""
    return a.vec.dot(b.vec) + a.data_dot(b)


def full_norm(a):
    return math.sqrt(max(full_dot(a, a), 0.0))


def smooth(p):
    """A smooth positive scalar field of the coordinates, with phase p."""
    return lambda *x: 1.0 + sum(0.3 * math.sin(2 * math.pi * (c + 0.13 * q + p)) for q, c in enumerate(x))


def scalar_space(V):
    return V.type.degree in (0, V.manifold.dimension)


def field(V, f):
    """f (a scalar field) as the form's value: on (n-1)-forms the flux of the vector field (f, ..., f)."""
    if scalar_space(V):
        return f, dl.FieldKind.COMPONENTS
    n = V.manifold.dimension
    return (lambda *x: (f(*x),) * n), dl.FieldKind.N_MINUS_ONE_FORM


def set_exterior(a, p):
    f, kind = field(a.space, smooth(p))
    a.set_exterior_values(f, kind=kind)


def positive(V, p, exterior=True):
    """Smooth positive values plus small noise, with smooth positive exterior values."""
    f, kind = field(V, smooth(p))
    a = V.from_function(f, kind=kind)
    a.axpy(0.02, random_form(V, int(100 * p) + 1))
    if exterior:
        set_exterior(a, p + 0.3)
    return a


def with_exterior(V, seed):
    """Random owned values and exterior values (a direction with data)."""
    v = random_form(V, seed)
    set_exterior(v, 0.1 * seed)
    return v


def with_natural(V, seed):
    """Random owned values and random natural boundary data."""
    v = random_form(V, seed)
    v.set_boundary_values(random_form(V.boundary_space(), seed + 50))
    return v


def covector(R, seed):
    """A random covector with exterior values and, on the dual complex, natural data (the data
    parts that operators which write data pair with)."""
    w = random_form(R, seed)
    if scalar_space(R):
        set_exterior(w, 0.01 * seed)
    if R.complex == dl.Complex.DUAL and R.type.degree < R.manifold.dimension:
        w.set_boundary_values(random_form(R.boundary_space(), seed + 1))
    return w


def check_leaves(y, leaves, p, v, kind=L.EXACT, linear=False, reads_data=True):
    """The tangent and adjoint graphs of y in its leaves at p along v, as in the C++ DataParts tests."""
    R = y.space
    dirs = [dl.Expr.argument(leaf.space, f"d{i}") for i, leaf in enumerate(leaves)]
    T = dl.ComposedOperator(dl.tangent(y, list(zip(leaves, dirs)), kind), leaves + dirs)
    yt = T(*p, *v)
    we = dl.Expr.argument(R, "w")
    zs = dl.adjoint(y, we, leaves, kind)
    w = covector(R, 61)
    z = [dl.ComposedOperator(zi, leaves + [we])(*p, w) for zi in zs]
    rhs = sum(full_dot(vi, zi) for vi, zi in zip(v, z))
    scale = max([1.0, full_norm(yt) * full_norm(w)] + [full_norm(vi) * full_norm(zi) for vi, zi in zip(v, z)])
    assert full_dot(yt, w) == pytest.approx(rhs, abs=1e-11 * scale), "tangents and covectors"
    data = sum(zi.data_dot(zi) for zi in z)
    if reads_data:
        assert data > 1e-16, "the output depends on the data"
    # Taylor along v, data included.
    G = dl.ComposedOperator(y, leaves)
    y0 = G(*p)
    r = []
    for h in (1e-3, 1e-4):
        ph = []
        for pi, vi in zip(p, v):
            q = pi.copy()
            q.axpy(h, vi)
            q.add_data(h, vi)
            ph.append(q)
        d = G(*ph)
        d.axpy(-1, y0)
        d.add_data(-1, y0)
        d.axpy(-h, yt)
        d.add_data(-h, yt)
        r.append(full_norm(d))
    tol = 1e-11 * max(1.0, full_norm(y0))
    if linear:
        assert r[0] < tol, f"Taylor (linear) {r}"
    else:
        assert r[1] < tol or r[0] / r[1] > 30, f"Taylor {r}"
    return data


def check_data_leaf(y, x, g, seed=0):
    """Natural data g of x as a leaf of y (linear in both)."""
    px = random_form(x.space, seed + 1)
    pg = random_form(g.space, seed + 2)
    vx = with_natural(x.space, seed + 3)
    vg = random_form(g.space, seed + 4)
    # The adjoint in g is a covector in the boundary space (a plain form): its data part is empty,
    # so the dependence on g shows in its owned values.
    check_leaves(y, [x, g], [px, pg], [vx, vg], linear=True, reads_data=False)
    w = dl.Expr.argument(y.space, "w")
    Z = dl.ComposedOperator(dl.adjoint(y, w, [x, g])[1], [x, g, w])
    assert Z(px, pg, covector(y.space, seed + 5)).norm("max") > 1e-12, "the output depends on g"


MAPPINGS = [dl.GridMapping.straight_on_primal(), dl.GridMapping.twisted_on_primal()]


@pytest.mark.parametrize("mapping", MAPPINGS)
@pytest.mark.parametrize("variant", [dl.GalerkinVariant.MASS, dl.GalerkinVariant.CROSS_PAIRED])
def test_mgd_stars_take_boundary_data(mapping, variant):
    # The sparse MGD star from dual forms reads their natural data through its wall columns.
    M = box(2, 10 if PETSc.COMM_WORLD.size > 1 else 6, mapping, stencil_width=5)
    for k in range(2):
        V = hosted(M, k, primal=False)
        h = dl.HodgeOptions.mgd(4, variant)
        h.sparse_from = (dl.Complex.DUAL,) * 3 + (None,)
        S = dl.HodgeStar(V, h)
        assert S.reads_boundary_data
        x, g = dl.Expr.argument(V, "x"), dl.Expr.argument(V.boundary_space(), "g")
        check_data_leaf(S(dl.with_boundary_values(x, g)), x, g, seed=10 * k)


@pytest.mark.parametrize("mapping", MAPPINGS)
def test_collocation_star_writes_data_that_d_reads(mapping):
    # The cross-paired collocation star writes the natural data of its result, which d reads.
    M = box(2, 12, mapping)
    for k in (1, 2):
        V = hosted(M, k, primal=True)
        S = dl.HodgeStar(V, dl.HodgeOptions.collocation(4, dl.CollocationVariant.CROSS_PAIRED))
        assert S.writes_boundary_data
        d = dl.ExteriorDerivative(S.range)
        x = dl.Expr.argument(V, "x")
        y = d(S(x))
        px, v, w = random_form(V, 1), random_form(V, 2), random_form(d.range, 3)
        vv = dl.Expr.argument(V, "v")
        Tn = dl.ComposedOperator(dl.tangent(y, [(x, vv)]), [x, vv])
        t = Tn(px, v)
        want = d(S(v))
        diff = t.copy()
        diff -= want
        assert diff.norm("max") < 1e-11 * max(1.0, want.norm("max"))
        we = dl.Expr.argument(d.range, "w")
        A = dl.ComposedOperator(dl.adjoint(y, we, [x])[0], [x, we])
        z = A(px, w)
        assert t.vec.dot(w.vec) == pytest.approx(v.vec.dot(z.vec), abs=1e-9 * max(1.0, t.norm("max") * w.norm("max")))


@pytest.mark.parametrize("n", [2, 3])
def test_cups_take_boundary_data(n):
    N = 6 if n == 2 else 4
    # Straight cups of dual-hosted forms.
    M = box(n, N, dl.GridMapping.twisted_on_primal(), stencil_width=1)
    for k in range(n):
        for l in range(n - k):
            Va, Vb = M.space(k, dl.Orientation.STRAIGHT), M.space(l, dl.Orientation.STRAIGHT)
            W = dl.Wedge(Va, Vb, dl.CupProduct(symmetrized=True))
            bf = with_natural(Vb, 7)
            a, g = dl.Expr.argument(Va, "a"), dl.Expr.argument(Va.boundary_space(), "g")
            check_data_leaf(W(dl.with_boundary_values(a, g), dl.Expr.parameter(bf, "b")), a, g, seed=k + 3 * l)
    # Adjoint cups, the twisted form dual-hosted.
    M = box(n, N, dl.GridMapping.straight_on_primal(), stencil_width=1)
    for k in range(n):
        for l in range(n - k):
            Vb, Vc = M.space(k, dl.Orientation.STRAIGHT), M.space(l, dl.Orientation.TWISTED)
            W = dl.Wedge(Vb, Vc, dl.AdjointCup())
            bf = random_form(Vb, 8)
            c, g = dl.Expr.argument(Vc, "c"), dl.Expr.argument(Vc.boundary_space(), "g")
            check_data_leaf(W(dl.Expr.parameter(bf, "b"), dl.with_boundary_values(c, g)), c, g, seed=k + 3 * l)


@pytest.mark.parametrize("edge", [dl.QEdgeReconstruction.CENTERED, dl.QEdgeReconstruction.APVM])
@pytest.mark.parametrize("open_faces", [False, True])
def test_trisk_operators_take_boundary_data(edge, open_faces):
    # Q reads the boundary data of q at walls and, with open faces, the slot fluxes in the natural data
    # of F; W reads the slot fluxes.
    M = box(2, 12, dl.GridMapping.straight_on_primal())
    T0, T1, S1 = M.space(0, dl.Orientation.TWISTED), M.space(1, dl.Orientation.TWISTED), M.space(1, dl.Orientation.STRAIGHT)
    vel = random_form(S1, 1)
    regions = [dl.BoundaryRegion.all()] if open_faces else None
    Q = dl.TriskQ(T1, edge=edge, velocity=vel, open=regions)
    Ff, qf = with_natural(T1, 3), with_natural(T0, 4)
    q, gq = dl.Expr.argument(T0, "q"), dl.Expr.argument(T0.boundary_space(), "gq")
    check_data_leaf(Q(dl.with_boundary_values(q, gq), dl.Expr.parameter(Ff, "F")), q, gq, seed=20)
    if open_faces:
        F, gF = dl.Expr.argument(T1, "F"), dl.Expr.argument(T1.boundary_space(), "gF")
        check_data_leaf(Q(dl.Expr.parameter(qf, "q"), dl.with_boundary_values(F, gF)), F, gF, seed=30)
        W = dl.TriskW(T1, dl.TriskWeights.COMBINATORIAL, open=regions)
        check_data_leaf(W(dl.with_boundary_values(F, gF)), F, gF, seed=40)


def fixed_weno(order):
    return dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=dl.ReconstructionOptions(
        order, dl.WenoWeights.JIANG_SHU, epsilon_scale=dl.EpsilonScale.FIXED, fixed_epsilon=1e-6))


SCHEMES = {
    "upwind": lambda: dl.ExtrusionScheme(dl.Reconstruction.UPWIND),
    "centered": lambda: dl.ExtrusionScheme(dl.Reconstruction.CENTERED),
    "weno5": lambda: fixed_weno(5),
}


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("mapping", MAPPINGS)
@pytest.mark.parametrize("spec", list(SCHEMES))
def test_interior_product_takes_inflow_data(n, mapping, spec):
    # i_X alpha with alpha's exterior values a leaf: the reconstruction reads them in its weights.
    M = box(n, 16 if n == 1 else 8, mapping, stencil_width=4)
    XS, V = M.space(n - 1, dl.Orientation.TWISTED), M.space(n, dl.Orientation.TWISTED)
    ip = dl.InteriorProduct(XS, V, SCHEMES[spec]())
    X = positive(XS, 0.1)
    x, e = dl.Expr.argument(V, "x"), dl.Expr.argument(V, "e")
    y = ip(dl.Expr.parameter(X, "X"), dl.with_exterior_values(x, e))
    check_leaves(y, [x, e], [positive(V, 0.4, False), positive(V, 0.7)], [random_form(V, 5), with_exterior(V, 2)],
                 linear=spec != "weno5")


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("mapping", MAPPINGS)
@pytest.mark.parametrize("spec", ["upwind", "weno5"])
def test_lie_derivative_takes_inflow_data(n, mapping, spec):
    # L_X of a density: hosted on the dual complex its cut cells take the inflow pieces of the boundary
    # fluxes from the inflow data.
    M = box(n, 16 if n == 1 else 8, mapping, stencil_width=4)
    XS, V = M.space(n - 1, dl.Orientation.TWISTED), M.space(n, dl.Orientation.TWISTED)
    Lx = dl.LieDerivative(positive(XS, 0.1, False), V, SCHEMES[spec]())
    x, e = dl.Expr.argument(V, "x"), dl.Expr.argument(V, "e")
    check_leaves(Lx(dl.with_exterior_values(x, e)), [x, e], [positive(V, 0.4, False), positive(V, 0.7)],
                 [random_form(V, 5), with_exterior(V, 2)], linear=spec == "upwind")


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("inflow", [dl.SkewInflow.SAT, dl.SkewInflow.STRONG])
def test_skew_inflow_data_are_linear_inputs(n, inflow):
    # The SAT forcing and the strong inflow condition are linear in the inflow data.
    M = box(n, 16 if n == 1 else 8, dl.GridMapping.straight_on_primal(), stencil_width=4)
    XS, V = M.space(n - 1, dl.Orientation.TWISTED), M.space(0, dl.Orientation.STRAIGHT)
    S = dl.SkewLieDerivative(positive(XS, 0.1, False), V, inflow=inflow)
    x, e = dl.Expr.argument(V, "x"), dl.Expr.argument(V, "e")
    a = dl.with_exterior_values(x, e)
    y = S(a) if inflow == dl.SkewInflow.SAT else S(dl.impose_inflow(S, a))
    p, v = [positive(V, 0.4, False), positive(V, 0.7)], [random_form(V, 5), with_exterior(V, 2)]
    check_leaves(y, [x, e], p, v, linear=True)
    if inflow == dl.SkewInflow.STRONG:
        check_leaves(S.impose_inflow(a), [x, e], p, v, linear=True)


def test_inflow_data_without_derivatives_are_refused():
    # A mixing ratio keeps the derivatives in owned values: the exact derivative through the inflow data
    # throws, and the approximate one freezes them.
    M = box(1, 16, dl.GridMapping.twisted_on_primal(), stencil_width=4)
    XS, V = M.space(0, dl.Orientation.TWISTED), M.space(1, dl.Orientation.TWISTED)
    ip = dl.InteriorProduct(XS, V, fixed_weno(5), carrier=positive(V, 0.9), lower=0.0, upper=2.0)
    x, e = dl.Expr.argument(V, "x"), dl.Expr.argument(V, "e")
    y = ip(dl.Expr.parameter(positive(XS, 0.1), "X"), dl.with_exterior_values(x, e))
    with pytest.raises(TypeError):
        dl.tangent(y, [(e, dl.Expr.argument(V, "d"))])
    dl.tangent(y, [(e, dl.Expr.argument(V, "d"))], L.APPROXIMATE)
