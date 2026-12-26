"""Operator expressions and composed operators from Python."""

import os

import numpy as np
import pytest
from petsc4py import PETSc

import declib as dl
from declib import pointwise as pw

from test_contract import check_linear, manifold, random_form


def positive_form(space, seed):
    f = space.zeros()
    f.vec.setArray(np.random.default_rng(seed).uniform(0.5, 1.5, space.local_size))
    return f


def max_diff(a, b):
    d = a.copy()
    d -= b
    return d.norm("max")


def check_nonlinear(F, x, tol=1e-11):
    """Jacobian, approximate Jacobian and the Jacobian products agree; Taylor test if exact."""
    J = F.jacobian(x)
    check_linear(J, tol)
    check_linear(F.approximate_jacobian(x), tol)
    v, w = random_form(F.domain, 21), random_form(F.range, 22)
    jv, jv2 = J(v), F.range.zeros()
    F.apply_jacobian(x, v, jv2)
    assert max_diff(jv, jv2) < tol * (1 + jv.norm("max"))
    jt, jt2 = F.domain.zeros(), F.domain.zeros()
    J.apply_transpose(w, jt)
    F.apply_jacobian_transpose(x, w, jt2)
    assert max_diff(jt, jt2) < tol * (1 + jt.norm("max"))
    if F.has_exact_jacobian:
        f0 = F(x)
        r = []
        for h in (1e-2, 5e-3, 2.5e-3):
            xp = x.copy()
            xp.axpy(h, v)
            fp = F(xp)
            fp -= f0
            fp.axpy(-h, jv)
            r.append(fp.norm("max"))
        assert r[0] / r[1] > 3.5 and r[1] / r[2] > 3.5


def test_apply_and_structure():
    M = manifold(2, 6, stencil_width=3)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    V1 = M.space(1, dl.Orientation.STRAIGHT)
    d0 = dl.ExteriorDerivative(V0)
    w = dl.Wedge(V0, V1, dl.CupProduct())
    f = dl.Expr.argument(V0, "f")
    G = dl.ComposedOperator(pw.exp(f) * f + 3.0 * f - 1.0, [f])
    H = dl.ComposedOperator(w(f, d0(f)) + 2.0 * d0(f), [f])
    x = positive_form(V0, 1)
    assert max_diff(G(x), pw.exp(x) * x + 3.0 * x - 1.0) < 1e-13 * 10
    dx = d0(x)
    want = w(x, dx)
    want.axpy(2.0, dx)
    assert max_diff(H(x), want) < 1e-12
    assert G.structure is dl.Structure.NONLINEAR
    p = random_form(V0, 2)
    P = dl.Expr.parameter(p, "p")
    g = dl.Expr.argument(V0, "g")
    assert dl.ComposedOperator(d0(f), [f]).structure is dl.Structure.LINEAR
    assert dl.ComposedOperator(f + P, [f]).structure is dl.Structure.AFFINE
    assert dl.ComposedOperator(P * 2.0, [f]).structure is dl.Structure.CONSTANT
    assert dl.ComposedOperator(f * g, [f, g]).structure is dl.Structure.BILINEAR
    assert dl.ComposedOperator(f ** 2.0, [f]).structure is dl.Structure.NONLINEAR
    with pytest.raises(TypeError):
        f + d0(f)
    with pytest.raises(TypeError):
        dl.ComposedOperator(f + g, [f])


def test_compiled_evaluation():
    # Generated kernels (compiled once, then from the kernel cache) give the
    # node-by-node values; the cup product is lowered too.
    M = manifold(2, 6, stencil_width=3)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    V1 = M.space(1, dl.Orientation.STRAIGHT)
    d0 = dl.ExteriorDerivative(V0)
    s1 = dl.HodgeStar(V1)
    w = dl.Wedge(V0, V1, dl.CupProduct())
    f = dl.Expr.argument(V0, "f")
    outs = [s1(d0(f)) + 0.5 * s1(d0(f)), w(f, d0(f)) - 2.0 * d0(f), pw.exp(f) * f - f]
    C = dl.ComposedOperator(outs, [f], "compiled", evaluation="compiled")
    R = dl.ComposedOperator(outs, [f], "pernode", evaluation="pernode")
    assert C.evaluation == "compiled" and R.evaluation == "pernode"
    # Compiled by default; CTest pins node by node for the tests with PETSC_OPTIONS.
    default = "pernode" if "-declib_kernels pernode" in os.environ.get("PETSC_OPTIONS", "") else "compiled"
    assert dl.ComposedOperator(outs[0], [f]).evaluation == default
    x = positive_form(V0, 3)
    yc, yr = C(x), R(x)
    for a, b in zip(yc, yr):
        assert max_diff(a, b) < 1e-12 * (1 + b.norm("max"))
    text = C.explain()
    summary = text[text.index("kernels: "):].splitlines()[0]
    assert "node by node" not in summary and not summary.startswith("kernels: 0 ")
    # d and the star are lowered through the handles that keep the Python
    # operators alive, and the wedge: nothing is opaque.
    assert "node by node (opaque)" not in text, text
    assert "(d0): kernel" in text or "d0): kernel" in text
    assert "kernels:" not in R.explain()
    with pytest.raises(ValueError):
        dl.ComposedOperator(outs[0], [f], evaluation="fast")
    # Groups of kernels, with tiles of rows.
    T = dl.ComposedOperator(outs, [f], "tiled", evaluation="compiled", row_tile=(2, 3))
    for a, b in zip(T(x), yr):
        assert max_diff(a, b) < 1e-12 * (1 + b.norm("max"))
    assert "groups: " in T.explain()


def test_compiled_schedule():
    # The cost model buffers exp(u), which d reads at every neighbour (host
    # backends; device backends materialize it); schedule= overrides it (here
    # inlining the chain that holds it, or materializing or buffering a
    # value), and every schedule gives the node-by-node values.
    M = manifold(2, 6, stencil_width=2)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    d0 = dl.ExteriorDerivative(V0)
    s1 = dl.HodgeStar(d0.range)
    d1 = dl.ExteriorDerivative(s1.range)
    s0 = dl.inverse(dl.HodgeStar(V0))
    u = dl.Expr.argument(V0, "u")
    e = pw.exp(u)
    de = d0(e)
    sde = s1(de)
    dsde = d1(sde)
    out = s0(dsde)
    x = positive_form(V0, 5)
    ref = dl.ComposedOperator(out, [u], "pernode", evaluation="pernode")(x)
    auto = dl.ComposedOperator(out, [u], "auto", evaluation="compiled")
    ea = auto.explain()
    assert "buffered t" in ea or "costs more than materializing" in ea, ea
    inl = dl.ComposedOperator(out, [u], "inline", evaluation="compiled",
                              schedule={e: "inline", de: "inline", sde: "inline", dsde: "inline"})
    assert "groups: 1\n" in inl.explain(), inl.explain()
    mat = dl.ComposedOperator(out, [u], "materialize", evaluation="compiled", schedule=[(sde, "materialize")])
    assert "materialized by ComposedOptions::schedule" in mat.explain(), mat.explain()
    buf = dl.ComposedOperator(out, [u], "buffer", evaluation="compiled", schedule={sde: "buffer"})
    assert "groups: 1\n" in buf.explain(), buf.explain()
    for G in (auto, inl, mat, buf):
        assert max_diff(G(x), ref) < 1e-12 * (1 + ref.norm("max"))
    with pytest.raises(ValueError):
        dl.ComposedOperator(out, [u], evaluation="compiled", schedule={e: "fast"})
    with pytest.raises(TypeError):
        dl.ComposedOperator(out, [u], evaluation="compiled", schedule={pw.exp(dl.Expr.argument(V0, "v")): "inline"})


def test_compiled_derivatives():
    # The derivative operators of a compiled operator are compiled: on a
    # periodic grid every node, the transposes of d and the stars included,
    # runs as a generated kernel, with the node-by-node values; the Jacobian
    # products run them.
    M = manifold(2, 6)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    d0 = dl.ExteriorDerivative(V0)
    s1 = dl.HodgeStar(d0.range)
    d1 = dl.ExteriorDerivative(s1.range)
    s2 = dl.HodgeStar(d1.range)
    f = dl.Expr.argument(V0, "f")
    out = s2(d1(s1(d0(f)))) + f ** 3.0 + pw.exp(f) * f
    C = dl.ComposedOperator(out, [f], "compiled", evaluation="compiled")
    R = dl.ComposedOperator(out, [f], "pernode", evaluation="pernode")
    x, v, w = positive_form(V0, 4), random_form(V0, 5), random_form(V0, 6)
    for name in ("tangent_operator", "adjoint_operator"):
        Cd, Rd = getattr(C, name)(), getattr(R, name)()
        assert Cd.evaluation == "compiled" and Rd.evaluation == "pernode"
        second = v if name == "tangent_operator" else w
        a, b = Cd(x, second), Rd(x, second)
        assert max_diff(a, b) < 1e-12 * (1 + b.norm("max"))
        text = Cd.explain()
        assert "node by node" not in text, text
    jc, jr = V0.zeros(), V0.zeros()
    C.apply_jacobian(x, v, jc)
    R.apply_jacobian(x, v, jr)
    assert max_diff(jc, jr) < 1e-12 * (1 + jr.norm("max"))
    C.apply_jacobian_transpose(x, w, jc)
    R.apply_jacobian_transpose(x, w, jr)
    assert max_diff(jc, jr) < 1e-12 * (1 + jr.norm("max"))



def test_compiled_transposes_at_walls():
    # At walls the transpose of d on a dual-hosted space writes a data part,
    # the sums on the cells outside the domain: it runs as a generated
    # kernel and matches the node-by-node values, data included.
    M = manifold(2, 6, dl.Boundary.NONE)
    V = M.space(0, dl.Orientation.TWISTED)
    d = dl.ExteriorDerivative(V)
    w = dl.Expr.argument(d.range, "w")
    out = d.T(w)
    C = dl.ComposedOperator(out, [w], "compiled", evaluation="compiled")
    R = dl.ComposedOperator(out, [w], "pernode", evaluation="pernode")
    y = random_form(d.range, 7)
    a, b = C(y), R(y)
    assert b.has_data and a.has_data
    assert max_diff(a, b) < 1e-12 * (1 + b.norm("max"))
    assert abs(a.data_dot(a) - b.data_dot(b)) < 1e-12 * (1 + b.data_dot(b))
    assert abs(a.data_dot(b) - b.data_dot(b)) < 1e-12 * (1 + b.data_dot(b))
    text = C.explain()
    assert "for p outside the domain" in text and "node by node" not in text, text

def test_compiled_cup_products_at_walls():
    # The adjoint cup of a twisted and a straight form writes natural
    # boundary data at walls when its twisted argument carries some;
    # compiled, its rows on the extended boundary cells run as statements
    # outside the domain, with the node-by-node values and data.
    M = manifold(2, 6, dl.Boundary.NONE)
    V0 = M.space(0, dl.Orientation.TWISTED)
    V1 = M.space(1, dl.Orientation.STRAIGHT)
    w = dl.Wedge(V0, V1, dl.AdjointCup())
    f, g = dl.Expr.argument(V0, "f"), dl.Expr.argument(V1, "g")
    C = dl.ComposedOperator(w(f, g), [f, g], "compiled", evaluation="compiled")
    R = dl.ComposedOperator(w(f, g), [f, g], "pernode", evaluation="pernode")
    x, y = random_form(V0, 8), random_form(V1, 9)
    # Without natural data on the twisted argument the product has none either.
    a, b = C(x, y), R(x, y)
    assert not b.has_data and not a.has_data
    assert max_diff(a, b) < 1e-12 * (1 + b.norm("max"))
    x.set_boundary_values(random_form(V0.boundary_space(), 18))
    a, b = C(x, y), R(x, y)
    assert b.has_data and a.has_data
    assert max_diff(a, b) < 1e-12 * (1 + b.norm("max"))
    assert abs(a.data_dot(b) - b.data_dot(b)) < 1e-12 * (1 + b.data_dot(b))
    assert abs(a.data_dot(a) - b.data_dot(b)) < 1e-12 * (1 + b.data_dot(b))
    text = C.explain()
    assert "for p outside the domain" in text and "node by node" not in text, text


def test_compiled_high_order_and_material_stars():
    # The high-order star applied forward and the material star with its
    # coefficient as an input are lowered: compiled, no node runs node by
    # node, and the values match.
    topo = dl.StagTopology((8, 6), boundary=dl.Boundary.GHOSTED, stencil_width=2)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    V1 = M.space(1, dl.Orientation.STRAIGHT)
    h = dl.HodgeStar(V1, dl.HodgeOptions.high_order(4, dl.HighOrderVariant.FULL))
    C = [M.space(0, o) for o in (dl.Orientation.STRAIGHT, dl.Orientation.TWISTED)
         if M.space(0, o).complex is dl.Complex.DUAL][0]
    S = dl.MaterialHodgeStar(V1, C, average=dl.CoefficientAverage.HARMONIC)
    c, x = dl.Expr.argument(C, "c"), dl.Expr.argument(V1, "x")
    outs = [h(x), S(c, x)]
    Cm = dl.ComposedOperator(outs, [c, x], "compiled", evaluation="compiled")
    R = dl.ComposedOperator(outs, [c, x], "pernode", evaluation="pernode")
    cf = positive_form(C, 5)
    xf = random_form(V1, 6)
    a, b = Cm(cf, xf), R(cf, xf)
    for i in range(2):
        assert max_diff(a[i], b[i]) < 1e-12 * (1 + b[i].norm("max"))
    text = Cm.explain()
    assert "node by node" not in text and "tables" in text, text


def test_compiled_metric_stars():
    # The sparse Galerkin, discrete geometric, metric-averaged and MGD stars
    # (from primal and, for MGD, dual 1-forms at walls, whose wall columns
    # read natural data) are lowered as the rows of their matrices: compiled,
    # no node runs node by node, and the values and the adjoints match.
    topo = dl.StagTopology((10, 11), boundary=dl.Boundary.GHOSTED, stencil_width=5)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    S1 = M.space(1, dl.Orientation.STRAIGHT)
    T1 = M.space(1, dl.Orientation.TWISTED)
    opts = [dl.HodgeOptions.galerkin(), dl.HodgeOptions.discrete_geometric(),
            dl.HodgeOptions.metric_averaged(), dl.HodgeOptions.mgd(4)]
    x, y = dl.Expr.argument(S1, "x"), dl.Expr.argument(T1, "y")
    dual = dl.HodgeOptions.mgd(4)
    dual.sparse_from = (dl.Complex.DUAL,) * 4
    outs = [dl.HodgeStar(S1, h)(x) for h in opts] + [dl.HodgeStar(T1, dual)(y)]
    Cm = dl.ComposedOperator(outs, [x, y], "compiled", evaluation="compiled")
    R = dl.ComposedOperator(outs, [x, y], "pernode", evaluation="pernode")
    xf, yf = random_form(S1, 10), random_form(T1, 11)
    a, b = Cm(xf, yf), R(xf, yf)
    for i in range(len(outs)):
        assert max_diff(a[i], b[i]) < 1e-12 * (1 + b[i].norm("max"))
    text = Cm.explain()
    assert "node by node" not in text, text
    Ca, Ra = Cm.adjoint_operator(), R.adjoint_operator()
    ws = [random_form(Cm.ranges[i], 20 + i) for i in range(len(outs))]
    a, b = Ca(xf, yf, *ws), Ra(xf, yf, *ws)
    for i in range(2):
        assert max_diff(a[i], b[i]) < 1e-12 * (1 + b[i].norm("max"))
    assert "node by node" not in Ca.explain(), Ca.explain()


def test_compiled_collocation_stars():
    # The Mass and the cross-paired collocation star at walls run as chains of
    # generated kernels: no node runs node by node, and the values and the
    # adjoints match those of their matrices.
    topo = dl.StagTopology((11, 12), boundary=dl.Boundary.GHOSTED, stencil_width=2)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    S1 = M.space(1, dl.Orientation.STRAIGHT)
    x = dl.Expr.argument(S1, "x")
    for variant in (dl.CollocationVariant.MASS, dl.CollocationVariant.CROSS_PAIRED):
        star = dl.HodgeStar(S1, dl.HodgeOptions.collocation(4, variant))
        Cm = dl.ComposedOperator(star(x), [x], "compiled", evaluation="compiled")
        R = dl.ComposedOperator(star(x), [x], "pernode", evaluation="pernode")
        xf, w = random_form(S1, 10), random_form(R.ranges[0], 11)
        a, b = Cm(xf), R(xf)
        assert max_diff(a, b) < 1e-12 * (1 + b.norm("max"))
        text = Cm.explain()
        assert "a chain of" in text and "node by node" not in text, text
        a, b = Cm.adjoint_operator()(xf, w), R.adjoint_operator()(xf, w)
        assert max_diff(a, b) < 1e-12 * (1 + b.norm("max"))


def test_compiled_trisk_operators():
    # The TRiSK operators R, W, Phi, the kinetic energy, the mass flux and
    # F / rho_bar are lowered on a periodic grid: compiled, no node runs node
    # by node, and the values match.
    topo = dl.StagTopology((8, 6), boundary=dl.Boundary.PERIODIC)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    S1 = M.space(1, dl.Orientation.STRAIGHT)
    T1 = M.space(1, dl.Orientation.TWISTED)
    T2 = M.space(2, dl.Orientation.TWISTED)
    u, F, h = dl.Expr.argument(S1, "u"), dl.Expr.argument(T1, "F"), dl.Expr.argument(T2, "h")
    metric = dl.TriskWeights.METRIC
    outs = [dl.TriskR(T2, metric)(h), dl.TriskW(T1, metric)(F), dl.TriskPhi(S1)(u, F),
            dl.KineticEnergy(S1)(u), dl.MassFlux(S1)(h, u), dl.DensityWeightedVelocity(T1, T2)(F, h)]
    Cm = dl.ComposedOperator(outs, [u, F, h], "compiled", evaluation="compiled")
    R = dl.ComposedOperator(outs, [u, F, h], "pernode", evaluation="pernode")
    uf, Ff, hf = random_form(S1, 7), random_form(T1, 8), positive_form(T2, 9)
    a, b = Cm(uf, Ff, hf), R(uf, Ff, hf)
    for i in range(len(outs)):
        assert max_diff(a[i], b[i]) < 1e-12 * (1 + b[i].norm("max")), i
    text = Cm.explain()
    assert "node by node" not in text, text


def test_compiled_trisk_q_and_mass_flux_ratio():
    # The PV flux with WENO edge values (the upwind side a branch on the sign
    # of the velocity, an input) and the mass flux ratio with WENO depths (both
    # parts) run generated kernels, and so do their tangent and adjoint
    # operators, which match the nodes' own (exact in q and h, the derivative
    # of the active branch in u and F).
    M = manifold(2, 12, stencil_width=6)  # six cells per rank on 4 ranks
    T0, T1, T2 = (M.space(k, dl.Orientation.TWISTED) for k in (0, 1, 2))
    S1 = M.space(1, dl.Orientation.STRAIGHT)
    Q_ = dl.TriskQ(T1, edge=dl.QEdgeReconstruction.WENO, velocity=S1.zeros())  # its velocity is not read
    weno = dl.DepthReconstruction.WENO
    q, F, u = dl.Expr.argument(T0, "q"), dl.Expr.argument(T1, "F"), dl.Expr.argument(S1, "u")
    h, G, Gf = dl.Expr.argument(T2, "h"), dl.Expr.argument(S1, "G"), dl.Expr.argument(T1, "Gf")
    # The flux part reads its factor as a separate input: with node(h, F, F)
    # the derivatives in F (one per input slot that reads it) stay node by node.
    outs = [Q_.node(q, F, u), dl.MassFluxRatio.node(h, F, Gf, reconstruction=weno),
            dl.MassFluxRatio.node(h, F, G, reconstruction=weno, part="gradient")]
    args = [q, F, u, h, G, Gf]
    C = dl.ComposedOperator(outs, args, "compiled", evaluation="compiled")
    R = dl.ComposedOperator(outs, args, "pernode", evaluation="pernode")
    fh = dl.trisk_cell_measures(T2)
    noise = random_form(T2, 10)
    noise.vec.pointwiseMult(noise.vec, fh.vec)
    fh.vec.axpy(0.3, noise.vec)
    x = [random_form(T0, 3), random_form(T1, 4), random_form(S1, 5), fh, random_form(S1, 6), random_form(T1, 7)]
    a, b = C(*x), R(*x)
    for i in range(len(outs)):
        assert max_diff(a[i], b[i]) < 1e-12 * (1 + b[i].norm("max")), i
    assert "node by node" not in C.explain(), C.explain()
    piecewise = dl.Linearization.PIECEWISE
    d = [random_form(V, 20 + i) for i, V in enumerate((T0, T1, S1, T2, S1, T1))]
    Ct, Rt = C.tangent_operator(kind=piecewise), R.tangent_operator(kind=piecewise)
    p, r = Ct(*x, *d), Rt(*x, *d)
    for i in range(len(outs)):
        assert max_diff(p[i], r[i]) < 1e-11 * (1 + r[i].norm("max")), i
    assert "node by node" not in Ct.explain(), Ct.explain()
    w = [random_form(S1, 30), random_form(T1, 31), random_form(S1, 32)]
    Ca, Ra = C.adjoint_operator(kind=piecewise), R.adjoint_operator(kind=piecewise)
    p, r = Ca(*x, *w), Ra(*x, *w)
    for i in range(len(args)):
        assert max_diff(p[i], r[i]) < 1e-11 * (1 + r[i].norm("max")), i
    assert "node by node" not in Ca.explain(), Ca.explain()


def test_compiled_scalings():
    # Forms scaled by pairs, inner products, sums, maxima and the numbers of
    # a GlobalSpace: the scalars are reductions computed by generated kernels
    # (summed over the ranks), no node runs node by node, and the values and
    # the tangents match.
    M = manifold(2, 6)
    V = M.space(1, dl.Orientation.STRAIGHT)
    D = V.dual_space()
    G = dl.GlobalSpace(M, 2)
    a, x, b, g = dl.Expr.argument(V, "a"), dl.Expr.argument(V, "x"), dl.Expr.argument(D, "b"), dl.Expr.argument(G, "g")
    outs = [dl.pair(a, b) / (dl.inner(a, a) + 1.0).sqrt() * x,
            (dl.max_of(a) - dl.sum_of(x)) * x + dl.component(g, 1) * a]
    Cm = dl.ComposedOperator(outs, [a, x, b, g], "compiled", evaluation="compiled")
    R = dl.ComposedOperator(outs, [a, x, b, g], "pernode", evaluation="pernode")
    fa, fx, fb, fg = random_form(V, 3), random_form(V, 4), random_form(D, 5), G.form([0.7, -0.3])
    p, q = Cm(fa, fx, fb, fg), R(fa, fx, fb, fg)
    for i in range(len(outs)):
        assert max_diff(p[i], q[i]) < 1e-12 * (1 + q[i].norm("max")), i
    text = Cm.explain()
    assert "node by node" not in text, text
    # The tangent of the first output in a, x and b.
    y = outs[0]
    Ct = dl.ComposedOperator(y, [a, x, b], "compiled", evaluation="compiled").tangent_operator()
    Rt = dl.ComposedOperator(y, [a, x, b], "pernode", evaluation="pernode").tangent_operator()
    d = [random_form(V, 6), random_form(V, 7), random_form(D, 8)]
    assert max_diff(Ct(fa, fx, fb, *d), Rt(fa, fx, fb, *d)) < 1e-12 * (1 + Rt(fa, fx, fb, *d).norm("max"))
    assert "node by node" not in Ct.explain(), Ct.explain()


def test_compiled_extrusions():
    # The extrusion interior product on periodic pencils (WENO5 with the
    # domain-mean epsilon as a reduction, the upwind side as a branch) runs
    # generated kernels, and so do its tangent and adjoint operators, which
    # match the node's own (piecewise: the derivative of the active branch).
    M = manifold(2, 10, stencil_width=5)  # five cells per rank on 4 ranks
    XS = M.space(1, dl.Orientation.TWISTED)
    V = M.space(2, dl.Orientation.TWISTED)
    ip = dl.InteriorProduct(XS, V, dl.ExtrusionScheme(dl.Reconstruction.WENO5, velocity_order=4))
    X, h = dl.Expr.argument(XS, "X"), dl.Expr.argument(V, "h")
    y = ip(X, h)
    C = dl.ComposedOperator(y, [X, h], "compiled", evaluation="compiled")
    R = dl.ComposedOperator(y, [X, h], "pernode", evaluation="pernode")
    fX, fh = random_form(XS, 3), positive_form(V, 4)
    assert max_diff(C(fX, fh), R(fX, fh)) < 1e-12 * (1 + R(fX, fh).norm("max"))
    assert "node by node" not in C.explain(), C.explain()
    piecewise = dl.Linearization.PIECEWISE
    dX, dh, w = random_form(XS, 5), random_form(V, 6), random_form(ip.range, 7)
    Ct, Rt = C.tangent_operator(kind=piecewise), R.tangent_operator(kind=piecewise)
    t = Rt(fX, fh, dX, dh)
    assert max_diff(Ct(fX, fh, dX, dh), t) < 1e-11 * (1 + t.norm("max"))
    assert "node by node" not in Ct.explain(), Ct.explain()
    Ca, Ra = C.adjoint_operator(kind=piecewise), R.adjoint_operator(kind=piecewise)
    p, q = Ca(fX, fh, w), Ra(fX, fh, w)
    for i in range(2):
        assert max_diff(p[i], q[i]) < 1e-11 * (1 + q[i].norm("max")), i
    assert "node by node" not in Ca.explain(), Ca.explain()


def test_compiled_limited_extrusions():
    # The limited pencil schemes (TVD limiter, MP5, WENO-Z with THINC-BVD):
    # the limiters' comparisons are branches of the generated kernels; the
    # values match, and so do the tangents (MP5 on periodic axes never reads
    # the epsilon of its WENO5 fallback: its derivative is piecewise too).
    M = manifold(2, 10, stencil_width=5)  # five cells per rank on 4 ranks
    XS = M.space(1, dl.Orientation.TWISTED)
    V = M.space(1, dl.Orientation.STRAIGHT)
    R = dl.Reconstruction
    bvd = dl.ReconstructionOptions(order=5, weights=dl.WenoWeights.Z, bvd=True,
                                   epsilon_scale=dl.EpsilonScale.FIXED)
    for scheme, piecewise in ((dl.ExtrusionScheme(R.LIMITED), True), (dl.ExtrusionScheme(R.MP5), True),
                              (dl.ExtrusionScheme(R.WENO, recon=bvd), True)):
        ip = dl.InteriorProduct(XS, V, scheme)
        X, h = dl.Expr.argument(XS, "X"), dl.Expr.argument(V, "h")
        C = dl.ComposedOperator(ip(X, h), [X, h], "compiled", evaluation="compiled")
        Rn = dl.ComposedOperator(ip(X, h), [X, h], "pernode", evaluation="pernode")
        fX, fh = random_form(XS, 3), random_form(V, 4)
        assert max_diff(C(fX, fh), Rn(fX, fh)) < 1e-12 * (1 + Rn(fX, fh).norm("max"))
        assert "node by node" not in C.explain(), C.explain()
        if not piecewise:
            continue
        kind = dl.Linearization.PIECEWISE
        dX, dh = random_form(XS, 5), random_form(V, 6)
        Ct, Rt = C.tangent_operator(kind=kind), Rn.tangent_operator(kind=kind)
        t = Rt(fX, fh, dX, dh)
        assert max_diff(Ct(fX, fh, dX, dh), t) < 1e-11 * (1 + t.norm("max"))
        assert "node by node" not in Ct.explain(), Ct.explain()


def test_compiled_bounded_extrusions():
    # The face bound and the mixing ratio (twisted 2-forms, a carrier with a
    # few empty cells): the bound's blend, the carrier's face value, the ratio
    # interval and the clips are branches of the generated kernels; the values
    # and the tangents match the node's.
    M = manifold(2, 10, stencil_width=5)
    XS = M.space(1, dl.Orientation.TWISTED)
    V = M.space(2, dl.Orientation.TWISTED)
    R = dl.Reconstruction
    fixed = dl.ReconstructionOptions(order=5, weights=dl.WenoWeights.Z, epsilon_scale=dl.EpsilonScale.FIXED)
    rho = V.zeros()
    rho.vec.setArray(np.random.default_rng(7).uniform(-0.2, 1.8, V.local_size) / 100.0)
    bounded = dl.ExtrusionScheme(R.WENO, recon=fixed, velocity_order=4, bound=dl.FaceBound.POSITIVE)
    relaxed = dl.ExtrusionScheme(R.LIMITED, ratio_bounds=dl.RatioBounds.RELAXED)
    for ip in (dl.InteriorProduct(XS, V, bounded), dl.InteriorProduct(XS, V, bounded, carrier=rho),
               dl.InteriorProduct(XS, V, relaxed, carrier=rho, lower=-2.0, upper=2.0)):
        X, h = dl.Expr.argument(XS, "X"), dl.Expr.argument(V, "h")
        C = dl.ComposedOperator(ip(X, h), [X, h], "compiled", evaluation="compiled")
        Rn = dl.ComposedOperator(ip(X, h), [X, h], "pernode", evaluation="pernode")
        fX, fh = random_form(XS, 3), random_form(V, 4)
        ref = Rn(fX, fh)
        assert max_diff(C(fX, fh), ref) < 1e-12 * (1 + ref.norm("max"))
        assert "node by node" not in C.explain(), C.explain()
        kind = dl.Linearization.PIECEWISE
        dX, dh = random_form(XS, 5), random_form(V, 6)
        Ct, Rt = C.tangent_operator(kind=kind), Rn.tangent_operator(kind=kind)
        t = Rt(fX, fh, dX, dh)
        assert max_diff(Ct(fX, fh, dX, dh), t) < 1e-11 * (1 + t.norm("max"))
        assert "node by node" not in Ct.explain(), Ct.explain()


def test_compiled_block_extrusions():
    # Block, directional and sector stencils: the blocks' least-squares maps
    # and indicator matrices are tables of the loop node, the multi-resolution
    # and directional weights expressions; the values match the node's, and
    # so do the tangents on blocks with a fixed epsilon.
    M = manifold(2, 10, stencil_width=5)  # five cells per rank on 4 ranks
    XS = M.space(1, dl.Orientation.TWISTED)
    V = M.space(1, dl.Orientation.STRAIGHT)
    R, S = dl.Reconstruction, dl.ExtrusionStencil
    z = dl.ReconstructionOptions(order=5, weights=dl.WenoWeights.Z, epsilon_scale=dl.EpsilonScale.FIXED)
    for scheme, derivatives in ((dl.ExtrusionScheme(R.WENO, recon=z, stencil=S.BLOCK, velocity_order=4), True),
                                (dl.ExtrusionScheme(R.WENO5, stencil=S.DIRECTIONAL), False),
                                (dl.ExtrusionScheme(R.WENO5, stencil=S.SECTOR), False)):
        ip = dl.InteriorProduct(XS, V, scheme)
        X, h = dl.Expr.argument(XS, "X"), dl.Expr.argument(V, "h")
        C = dl.ComposedOperator(ip(X, h), [X, h], "compiled", evaluation="compiled")
        Rn = dl.ComposedOperator(ip(X, h), [X, h], "pernode", evaluation="pernode")
        fX, fh = random_form(XS, 3), random_form(V, 4)
        assert max_diff(C(fX, fh), Rn(fX, fh)) < 1e-12 * (1 + Rn(fX, fh).norm("max"))
        assert "node by node" not in C.explain(), C.explain()
        if not derivatives:
            continue
        kind = dl.Linearization.PIECEWISE
        dX, dh = random_form(XS, 5), random_form(V, 6)
        Ct, Rt = C.tangent_operator(kind=kind), Rn.tangent_operator(kind=kind)
        t = Rt(fX, fh, dX, dh)
        assert max_diff(Ct(fX, fh, dX, dh), t) < 1e-11 * (1 + t.norm("max"))
        assert "node by node" not in Ct.explain(), Ct.explain()


def test_compiled_limited_block_extrusions():
    # Limiters on block stencils (twisted 2-forms): Barth and Jespersen's
    # limited linear blocks, the face bound, an offset reference and a
    # mixing ratio; values, and tangents where the node's derivative is of
    # the active branch, match the node's.
    M = manifold(2, 10, stencil_width=5)
    XS = M.space(1, dl.Orientation.TWISTED)
    V = M.space(2, dl.Orientation.TWISTED)
    R, S = dl.Reconstruction, dl.ExtrusionStencil
    fixed = dl.ReconstructionOptions(order=5, weights=dl.WenoWeights.Z, epsilon_scale=dl.EpsilonScale.FIXED)
    limited = dl.ExtrusionScheme(R.LIMITED, stencil=S.BLOCK, velocity_order=4, bound=dl.FaceBound.POSITIVE)
    bounded = dl.ExtrusionScheme(R.WENO, recon=fixed, stencil=S.BLOCK, velocity_order=4,
                                 bound=dl.FaceBound.POSITIVE)
    ref, rho = positive_form(V, 7), positive_form(V, 8)
    for ip in (dl.InteriorProduct(XS, V, limited),
               dl.InteriorProduct(XS, V, bounded),
               dl.InteriorProduct(XS, V, bounded, reference=ref),
               dl.InteriorProduct(XS, V, bounded, carrier=rho, lower=0.2, upper=3.0)):
        X, h = dl.Expr.argument(XS, "X"), dl.Expr.argument(V, "h")
        C = dl.ComposedOperator(ip(X, h), [X, h], "compiled", evaluation="compiled")
        Rn = dl.ComposedOperator(ip(X, h), [X, h], "pernode", evaluation="pernode")
        fX, fh = random_form(XS, 3), positive_form(V, 4)
        ref_value = Rn(fX, fh)
        assert max_diff(C(fX, fh), ref_value) < 1e-12 * (1 + ref_value.norm("max"))
        assert "node by node" not in C.explain(), C.explain()
        if Rn.derivative_quality(1) == dl.DerivativeQuality.APPROXIMATE:
            continue
        kind = dl.Linearization.PIECEWISE
        dX, dh = random_form(XS, 5), random_form(V, 6)
        Ct, Rt = C.tangent_operator(kind=kind), Rn.tangent_operator(kind=kind)
        t = Rt(fX, fh, dX, dh)
        assert max_diff(Ct(fX, fh, dX, dh), t) < 1e-11 * (1 + t.norm("max"))
        assert "node by node" not in Ct.explain(), Ct.explain()


def test_compiled_frozen_extrusions():
    # The frozen extrusion node E(s, omega; w, beta; rho) and its transposes
    # (twisted 2-forms): a WENO pencil, a face-bounded one, a mixing ratio
    # with the carrier as an input and Barth and Jespersen's limited blocks;
    # values, and the tangents of the value, match the nodes'.
    M = manifold(2, 12, stencil_width=6)
    XS = M.space(1, dl.Orientation.TWISTED)
    V = M.space(2, dl.Orientation.TWISTED)
    R, S = dl.Reconstruction, dl.ExtrusionStencil
    fixed = dl.ReconstructionOptions(order=5, weights=dl.WenoWeights.Z, epsilon_scale=dl.EpsilonScale.FIXED)
    weno = dl.ExtrusionScheme(R.WENO, recon=fixed, velocity_order=4)
    bounded = dl.ExtrusionScheme(R.WENO, recon=fixed, velocity_order=4, bound=dl.FaceBound.POSITIVE)
    limited = dl.ExtrusionScheme(R.LIMITED, stencil=S.BLOCK, velocity_order=4)
    rho = positive_form(V, 8)
    for ip, mixing in ((dl.InteriorProduct(XS, V, weno), False),
                       (dl.InteriorProduct(XS, V, bounded), False),
                       (dl.InteriorProduct(XS, V, bounded, carrier=rho, lower=0.2, upper=3.0), True),
                       (dl.InteriorProduct(XS, V, limited), False)):
        s, om, w, b = (dl.Expr.argument(XS, "s"), dl.Expr.argument(V, "omega"), dl.Expr.argument(XS, "w"),
                       dl.Expr.argument(V, "beta"))
        y, r = dl.Expr.argument(ip.range, "y"), dl.Expr.argument(V, "rho")
        carrier = r if mixing else None
        outs = [ip.frozen_extrusion(s, om, w, b, carrier=carrier),
                ip.frozen_extrusion(s, om, b, y, "transpose_in_velocity", carrier),
                ip.frozen_extrusion(s, om, w, y, "transpose_in_form", carrier)]
        args = [s, om, w, b, y] + ([r] if mixing else [])
        C = dl.ComposedOperator(outs, args, "compiled", evaluation="compiled")
        Rn = dl.ComposedOperator(outs, args, "pernode", evaluation="pernode")
        x = [random_form(XS, 3), positive_form(V, 4), random_form(XS, 5), random_form(V, 6), random_form(ip.range, 7)]
        if mixing:
            x.append(positive_form(V, 9))
        got, want = C(*x), Rn(*x)
        for g, e in zip(got, want):
            assert max_diff(g, e) < 1e-12 * (1 + e.norm("max"))
        assert "node by node" not in C.explain(), C.explain()
        # The tangent of the value (the transposes' derivatives with a face bound stay the nodes').
        kind = dl.Linearization.PIECEWISE
        args = [s, om, w, b] + ([r] if mixing else [])
        x = x[:4] + x[5:]
        C = dl.ComposedOperator(outs[0], args, "compiled", evaluation="compiled")
        Rn = dl.ComposedOperator(outs[0], args, "pernode", evaluation="pernode")
        spaces = [XS, V, XS, V] + ([V] if mixing else [])
        dx = [random_form(sp, 10 + i) for i, sp in enumerate(spaces)]
        Ct, Rt = C.tangent_operator(kind=kind), Rn.tangent_operator(kind=kind)
        t = Rt(*x, *dx)
        assert max_diff(Ct(*x, *dx), t) < 1e-11 * (1 + t.norm("max"))
        assert "node by node" not in Ct.explain(), Ct.explain()


def test_compiled_lie_derivatives():
    # L_X alpha as one generated kernel (its graph inlined): a density with
    # WENO-Z, a momentum density with the adjoint fiber term, and the skew
    # form of the centered Lie derivative; values match the nodes', and so
    # does the tangent where the derivative is exact.
    M = manifold(2, 12, stencil_width=6)
    F = M.space(1, dl.Orientation.TWISTED)
    Vn = M.space(2, dl.Orientation.TWISTED)
    Vm = M.space(2, dl.Orientation.TWISTED, dl.Bundle.cotangent(2, dl.Orientation.STRAIGHT))
    S0 = M.space(0, dl.Orientation.STRAIGHT)
    U = Vm.dual_space()
    fixed = dl.ReconstructionOptions(order=5, weights=dl.WenoWeights.Z, epsilon_scale=dl.EpsilonScale.FIXED)
    weno = dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=fixed, velocity_order=4)
    centered = dl.ExtrusionScheme()
    X, u = random_form(F, 3), random_form(U, 4)
    cases = ((dl.LieDerivative(X, Vn, weno), Vn, True),
             (dl.LieDerivative(u, Vm, centered, fiber="adjoint"), Vm, True),
             (dl.SkewLieDerivative(u, S0, centered), S0, True))
    for i, (L, V, tangent) in enumerate(cases):
        a = dl.Expr.argument(V, "alpha")
        y = a - 0.1 * L(a)
        C = dl.ComposedOperator(y, [a], "compiled", evaluation="compiled")
        Rn = dl.ComposedOperator(y, [a], "pernode", evaluation="pernode")
        x = positive_form(V, 5 + i)
        got, want = C(x), Rn(x)
        assert max_diff(got, want) < 1e-12 * (1 + want.norm("max"))
        assert "node by node" not in C.explain(), C.explain()
        if tangent:
            kind = dl.Linearization.PIECEWISE
            dx = random_form(V, 20 + i)
            Ct, Rt = C.tangent_operator(kind=kind), Rn.tangent_operator(kind=kind)
            t = Rt(x, dx)
            assert max_diff(Ct(x, dx), t) < 1e-11 * (1 + t.norm("max"))
            assert "node by node" not in Ct.explain(), Ct.explain()


def test_compiled_boundary_data_nodes():
    # with_exterior_values, constant with_boundary_values and impose_inflow as
    # generated kernels at walls: owned values, natural data and exterior
    # values match the node-by-node evaluation, and so do the tangent and
    # adjoint operators of with_exterior_values.
    M = manifold(2, 8, dl.Boundary.NONE, stencil_width=3)
    V = M.space(0, dl.Orientation.TWISTED)
    S0 = M.space(0, dl.Orientation.STRAIGHT)
    d = dl.ExteriorDerivative(V)
    x, e = dl.Expr.argument(V, "x"), dl.Expr.argument(V, "e")
    gb = random_form(V.boundary_space(), 3)
    for y, args, vals in ((dl.with_exterior_values(x, e), [x, e], None),
                          (d(dl.with_boundary_values(x, dl.Expr.constant(gb, "g"))), [x], None)):
        C = dl.ComposedOperator(y, args, "compiled", evaluation="compiled")
        R = dl.ComposedOperator(y, args, "pernode", evaluation="pernode")
        xv, ev = random_form(V, 4), random_form(V, 5)
        ev.set_exterior_values(lambda *c: 1.0 + 0.5 * c[0])
        inputs = (xv, ev)[:len(args)]
        a, b = C(*inputs), R(*inputs)
        assert max_diff(a, b) < 1e-12 * (1 + b.norm("max"))
        assert abs(a.data_dot(a) - b.data_dot(b)) < 1e-12 * (1 + b.data_dot(b))
        assert abs(a.data_dot(b) - b.data_dot(b)) < 1e-12 * (1 + b.data_dot(b))
        assert "node by node" not in C.explain(), C.explain()
        assert C.explain().count("opaque") == 0, C.explain()
        if len(args) == 2:
            assert a.has_exterior_values
            Ct, Rt = C.tangent_operator(), R.tangent_operator()
            dx, de = random_form(V, 6), random_form(V, 7)
            de.set_exterior_values(lambda *c: 0.3 - c[1])
            t, tr = Ct(xv, ev, dx, de), Rt(xv, ev, dx, de)
            assert max_diff(t, tr) < 1e-12 * (1 + tr.norm("max"))
            assert abs(t.data_dot(tr) - tr.data_dot(tr)) < 1e-12 * (1 + tr.data_dot(tr))
    # impose_inflow with inflow data from a parameter.
    Xf = M.space(1, dl.Orientation.TWISTED).from_vector_field(lambda *c: (0.7, -0.45), dl.FieldKind.N_MINUS_ONE_FORM)
    Xf.set_exterior_values(Xf.space.from_vector_field(lambda *c: (0.7, -0.45), dl.FieldKind.N_MINUS_ONE_FORM))
    L = dl.SkewLieDerivative(Xf, S0, dl.ExtrusionScheme(), inflow=dl.SkewInflow.STRONG)
    data = S0.zeros()
    data.set_exterior_values(lambda *c: 1.0 + 0.5 * c[0])
    s = dl.Expr.argument(S0, "s")
    y = dl.impose_inflow(L, dl.with_exterior_values(s, dl.Expr.parameter(data, "data")))
    C = dl.ComposedOperator(y, [s], "compiled", evaluation="compiled")
    R = dl.ComposedOperator(y, [s], "pernode", evaluation="pernode")
    sv = random_form(S0, 8)
    a, b = C(sv), R(sv)
    assert max_diff(a, b) < 1e-12 * (1 + b.norm("max"))
    assert max_diff(b, sv) > 1e-3
    assert "node by node" not in C.explain() and C.explain().count("opaque") == 0, C.explain()


def test_compiled_wall_extrusions():
    # The extrusion at walls (WENO5 on a twisted 2-form, a straight 1-form
    # velocity read through order fallbacks): each wall class of faces is a
    # branch, exterior values of the velocity and the density are read when
    # the forms have them. Values, tangents and adjoints match the node's.
    M = manifold(2, 12, dl.Boundary.GHOSTED, mapping=dl.GridMapping.twisted_on_primal(), stencil_width=6)
    XS = M.space(1, dl.Orientation.TWISTED)
    V = M.space(2, dl.Orientation.TWISTED)
    ip = dl.InteriorProduct(XS, V, dl.ExtrusionScheme(dl.Reconstruction.WENO5, velocity_order=4))
    X, h = dl.Expr.argument(XS, "X"), dl.Expr.argument(V, "h")
    y = ip(X, h)
    C = dl.ComposedOperator(y, [X, h], "compiled", evaluation="compiled")
    R = dl.ComposedOperator(y, [X, h], "pernode", evaluation="pernode")
    piecewise = dl.Linearization.PIECEWISE
    for exterior in (False, True):
        fX, fh = random_form(XS, 3), positive_form(V, 4)
        if exterior:
            fX.set_exterior_values(XS.from_vector_field(lambda *c: (0.6, -0.3), dl.FieldKind.N_MINUS_ONE_FORM))
            fh.set_exterior_values(lambda *c: 1.0 + 0.25 * c[0])
        a, b = C(fX, fh), R(fX, fh)
        assert max_diff(a, b) < 1e-12 * (1 + b.norm("max"))
        assert "node by node" not in C.explain(), C.explain()
        dX, dh, w = random_form(XS, 5), random_form(V, 6), random_form(ip.range, 7)
        Ct, Rt = C.tangent_operator(kind=piecewise), R.tangent_operator(kind=piecewise)
        t = Rt(fX, fh, dX, dh)
        assert max_diff(Ct(fX, fh, dX, dh), t) < 1e-11 * (1 + t.norm("max"))
        assert "node by node" not in Ct.explain(), Ct.explain()
        Ca, Ra = C.adjoint_operator(kind=piecewise), R.adjoint_operator(kind=piecewise)
        p, q = Ca(fX, fh, w), Ra(fX, fh, w)
        for i in range(2):
            assert max_diff(p[i], q[i]) < 1e-11 * (1 + q[i].norm("max")), i
        assert "node by node" not in Ca.explain(), Ca.explain()


def test_compiled_reference_extrusions():
    # Offset and ratio references (twisted 2-forms): the deviation and the
    # reference's face values are expressions of the held forms, in one pass
    # or two; values and tangents in the form match the node's.
    M = manifold(2, 10, stencil_width=5)
    XS = M.space(1, dl.Orientation.TWISTED)
    V = M.space(2, dl.Orientation.TWISTED)
    R = dl.Reconstruction
    fixed = dl.ReconstructionOptions(order=5, weights=dl.WenoWeights.Z, epsilon_scale=dl.EpsilonScale.FIXED)
    weno = dl.ExtrusionScheme(R.WENO, recon=fixed, velocity_order=4)
    bounded = dl.ExtrusionScheme(R.WENO, recon=fixed, velocity_order=4, bound=dl.FaceBound.POSITIVE)
    ref, rho, rref = positive_form(V, 7), positive_form(V, 8), positive_form(V, 9)
    for ip in (dl.InteriorProduct(XS, V, weno, reference=ref),
               dl.InteriorProduct(XS, V, weno, reference=ref, reference_face_order=4, reference_single_pass=False),
               dl.InteriorProduct(XS, V, bounded, reference=ref),
               dl.InteriorProduct(XS, V, bounded, carrier=rho, lower=0.2, upper=3.0, reference=rref,
                                  reference_carrier=rho)):
        X, h = dl.Expr.argument(XS, "X"), dl.Expr.argument(V, "h")
        C = dl.ComposedOperator(ip(X, h), [X, h], "compiled", evaluation="compiled")
        Rn = dl.ComposedOperator(ip(X, h), [X, h], "pernode", evaluation="pernode")
        fX, fh = random_form(XS, 3), random_form(V, 4)
        ref_value = Rn(fX, fh)
        assert max_diff(C(fX, fh), ref_value) < 1e-12 * (1 + ref_value.norm("max"))
        assert "node by node" not in C.explain(), C.explain()
        # The derivative in the form (the nodes' derivatives in X with a
        # reference are approximate; bounded ratio references' in h too).
        Xp = dl.Expr.parameter(fX, "X")
        C = dl.ComposedOperator(ip(Xp, h), [h], "compiled", evaluation="compiled")
        Rn = dl.ComposedOperator(ip(Xp, h), [h], "pernode", evaluation="pernode")
        if Rn.derivative_quality(1) == dl.DerivativeQuality.APPROXIMATE:
            continue
        kind = dl.Linearization.PIECEWISE
        dh = random_form(V, 6)
        Ct, Rt = C.tangent_operator(kind=kind), Rn.tangent_operator(kind=kind)
        t = Rt(fh, dh)
        assert max_diff(Ct(fh, dh), t) < 1e-11 * (1 + t.norm("max"))
        assert "node by node" not in Ct.explain(), Ct.explain()


def test_compiled_assembly():
    # A compiled operator assembles its Jacobians with a generated kernel
    # that writes the matrix values in place; the matrices match the
    # node-by-node products, transposes included.
    M = manifold(2, 6)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    d0 = dl.ExteriorDerivative(V0)
    s1 = dl.HodgeStar(d0.range)
    d1 = dl.ExteriorDerivative(s1.range)
    s2 = dl.HodgeStar(d1.range)
    f = dl.Expr.argument(V0, "f")
    out = s2(d1(s1(d0(f)))) + f ** 3.0 + pw.exp(f) * f
    C = dl.ComposedOperator(out, [f], "compiled", evaluation="compiled")
    R = dl.ComposedOperator(out, [f], "pernode", evaluation="pernode")
    x = positive_form(V0, 4)
    for how in ("assemble", "assemble_transpose"):
        A = getattr(C.jacobian(x), how)("aij")
        B = getattr(R.jacobian(x), how)("aij")
        scale = B.norm(PETSc.NormType.INFINITY)
        A.axpy(-1.0, B, PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
        assert A.norm(PETSc.NormType.INFINITY) < 1e-12 * (1 + scale), how



def test_compiled_functional():
    # A compiled functional's gradient (through the compiled adjoint
    # operator) and Hessian action agree with the node-by-node functional.
    M = manifold(2, 6)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    d0 = dl.ExteriorDerivative(V0)
    s1 = dl.HodgeStar(d0.range)
    d1 = dl.ExteriorDerivative(s1.range)
    s2 = dl.HodgeStar(d1.range)
    f = dl.Expr.argument(V0, "f")
    out = s2(d1(s1(d0(f)))) + f ** 3.0 + pw.exp(f) * f
    J = 0.5 * dl.inner(out, out)
    C = dl.ComposedFunctional(J, [f], "compiled", evaluation="compiled")
    R = dl.ComposedFunctional(J, [f], "pernode", evaluation="pernode")
    x, v = positive_form(V0, 4), random_form(V0, 5)
    assert C.value(x) == pytest.approx(R.value(x), rel=1e-12)
    gc, gr = V0.dual_space().zeros(), V0.dual_space().zeros()
    C.gradient(x, gc)
    R.gradient(x, gr)
    assert max_diff(gc, gr) < 1e-12 * (1 + gr.norm("max"))
    hc, hr = V0.dual_space().zeros(), V0.dual_space().zeros()
    C.hessian_action(x, v, hc)
    R.hessian_action(x, v, hr)
    assert max_diff(hc, hr) < 1e-12 * (1 + hr.norm("max"))


def test_collected_kernels(tmp_path, monkeypatch):
    # With DECLIB_KERNEL_COLLECT set, a compiled operator writes the source of
    # its kernels there, for linking into the extension ahead of time.
    M = manifold(2, 6)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    s1 = dl.HodgeStar(M.space(1, dl.Orientation.STRAIGHT))
    f = dl.Expr.argument(V0, "f")
    out = s1(dl.ExteriorDerivative(V0)(f)) * 0.5
    monkeypatch.setenv("DECLIB_KERNEL_COLLECT", str(tmp_path / "kernels"))
    C = dl.ComposedOperator(out, [f], "collected", evaluation="compiled")
    text = C.explain()
    assert "collected: " in text
    path = text[text.index("collected: ") + 11:].splitlines()[0]
    assert path.startswith(str(tmp_path / "kernels" / "declib_linked_")) and path.endswith(".cpp")
    with open(path) as src:
        assert "declib::register_linked_kernels(" in src.read()
    x = positive_form(V0, 4)
    R = dl.ComposedOperator(out, [f], "reference", evaluation="pernode")
    assert max_diff(C(x), R(x)) < 1e-12 * (1 + R(x).norm("max"))


def test_as_linear_is_the_lie_derivative():
    M = manifold(2, 6, stencil_width=3)
    XS = M.space(1, dl.Orientation.TWISTED)
    V = M.space(1, dl.Orientation.STRAIGHT)
    Xf = random_form(XS, 3)
    scheme = dl.ExtrusionScheme(dl.Reconstruction.UPWIND)
    ik = dl.InteriorProduct(XS, V, scheme)
    d = dl.ExteriorDerivative(V)
    ik1 = dl.InteriorProduct(XS, d.range, scheme)
    a, X = dl.Expr.argument(V, "a"), dl.Expr.parameter(Xf, "X")
    G = dl.ComposedOperator(dl.ExteriorDerivative(ik.range)(ik(X, a)) + ik1(X, d(a)), [a])
    A = G.as_linear()
    check_linear(A)
    L = dl.lie_derivative(Xf, V, scheme)
    v = random_form(V, 4)
    assert max_diff(A(v), L(v)) < 1e-13 * (1 + L(v).norm("max"))
    Xf.vec.scale(-2.0)  # parameters are held by reference
    L = dl.lie_derivative(Xf, V, scheme)
    assert max_diff(A(v), L(v)) < 1e-13 * (1 + L(v).norm("max"))


def test_as_bilinear_and_partials():
    M = manifold(2, 6, stencil_width=3)
    XS = M.space(1, dl.Orientation.TWISTED)
    V = M.space(1, dl.Orientation.STRAIGHT)
    ip = dl.InteriorProduct(XS, V, dl.ExtrusionScheme())
    X, a = dl.Expr.argument(XS, "X"), dl.Expr.argument(V, "a")
    G = dl.ComposedOperator(ip(X, a), [X, a])
    B = G.as_bilinear()
    Xf, af = random_form(XS, 5), random_form(V, 6)
    check_linear(B.fix_left(Xf))
    check_linear(B.fix_right(af))
    assert max_diff(B.fix_left(Xf)(af), ip(Xf, af)) < 1e-13
    # Partial derivatives and one reverse sweep for both.
    J0, J1 = G.jacobian([Xf, af], 0), G.jacobian([Xf, af], 1)
    wv = random_form(G.range, 7)
    z0, z1 = XS.zeros(), V.zeros()
    G.apply_jacobian_transpose([Xf, af], wv, [z0, z1])
    t0, t1 = XS.zeros(), V.zeros()
    J0.apply_transpose(wv, t0)
    J1.apply_transpose(wv, t1)
    assert max_diff(z0, t0) < 1e-13 and max_diff(z1, t1) < 1e-13
    z1b = V.zeros()
    G.apply_jacobian_transpose([Xf, af], wv, [None, z1b])
    assert max_diff(z1, z1b) == 0


def test_nonlinear_jacobians():
    M = manifold(2, 6, stencil_width=3)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    w00 = dl.Wedge(V0, V0, dl.CupProduct())
    f = dl.Expr.argument(V0, "f")
    ff = w00(f, f)
    G = dl.ComposedOperator(pw.sin(ff) + pw.log(f) * f + 0.5 / f + pw.max(f, 1.0) + f ** 1.5, [f])
    assert G.has_exact_jacobian
    x = positive_form(V0, 8)
    check_nonlinear(G.as_nonlinear(), x)
    r = G.check_jacobian(x, random_form(V0, 9))
    assert r[2] / r[3] > 3.5
    r2 = G.as_nonlinear().check_jacobian(x, random_form(V0, 9))
    assert r2 == pytest.approx(r, rel=1e-10)
    # WENO: the exact Jacobian is the derivative of the product, the approximate one its linearization.
    XS = M.space(1, dl.Orientation.TWISTED)
    V = M.space(1, dl.Orientation.STRAIGHT)
    Xf, af = random_form(XS, 10), random_form(V, 11)
    ip = dl.InteriorProduct(XS, V, dl.ExtrusionScheme(dl.Reconstruction.WENO5))
    a = dl.Expr.argument(V, "a")
    H = dl.ComposedOperator(ip(dl.Expr.parameter(Xf), a), [a])
    assert H.has_exact_jacobian and H.has_dense_jacobian
    v = random_form(V, 12)
    assert max_diff(H.jacobian(af)(v), ip.derivative_in_form(Xf, af)(v)) < 1e-13
    J = H.jacobian(af, kind=dl.Linearization.APPROXIMATE)
    assert max_diff(J(v), ip.linearization(Xf, af)(v)) < 1e-13
    check_nonlinear(H.as_nonlinear(), af)


def test_frozen_nodes():
    V0 = manifold(2, 6).space(0, dl.Orientation.STRAIGHT)
    f = dl.Expr.argument(V0, "f")
    G = dl.ComposedOperator(f + pw.exp(f).frozen(), [f])
    x, v = positive_form(V0, 13), random_form(V0, 14)
    assert max_diff(G.jacobian(x, kind=dl.Linearization.APPROXIMATE)(v), v) < 1e-14
    assert max_diff(G.jacobian(x)(v), v + pw.exp(x) * v) < 1e-13


def test_operators_as_nodes():
    """Lie derivatives, pointwise maps and Python operators inside expressions."""
    M = manifold(2, 6, stencil_width=3)
    XS = M.space(1, dl.Orientation.TWISTED)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    Xf = random_form(XS, 15)
    L = dl.LieDerivative(Xf, V0, dl.ExtrusionScheme(dl.Reconstruction.UPWIND))
    F = dl.PointwiseMap(V0, np.sin, np.cos)  # a Python callable

    class Square(dl.NonlinearOperator):
        def __init__(self):
            self.domain = self.range = V0

        def apply(self, x, y):
            y.vec.pointwiseMult(x.vec, x.vec)

        def jacobian(self, x):
            return Twice(x)

    class Twice(dl.LinearOperator):  # 2 diag(x), without a C++ handle
        def __init__(self, x):
            self.domain = self.range = V0
            self._x = x

        def apply(self, v, y):
            y.vec.pointwiseMult(self._x.vec, v.vec)
            y.vec.scale(2.0)

        def apply_transpose(self, w, z):
            self.apply(w, z)

    f = dl.Expr.argument(V0, "f")
    G = dl.ComposedOperator(L(f) + F(f) + Square()(f) + Twice(dl.pointwise.constant(V0, 1.0))(f), [f])
    x = positive_form(V0, 16)
    want = L(x) + pw.sin(x) + x * x
    want.axpy(2.0, x)
    assert max_diff(G(x), want) < 1e-12
    check_nonlinear(G.as_nonlinear(), x)
