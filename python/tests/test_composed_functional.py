"""Scalar expressions and composed functionals from Python."""

import numpy as np
import pytest

import declib as dl
from declib import pointwise as pw

from test_contract import manifold, random_form


def max_diff(a, b):
    d = a.copy()
    d -= b
    return d.norm("max")


@pytest.mark.parametrize("boundary", [dl.Boundary.PERIODIC, dl.Boundary.NONE])
def test_leaves_match_pairings_and_inner_products(boundary):
    M = manifold(2, 8, boundary)
    V1 = M.space(1, dl.Orientation.STRAIGHT)
    V2 = M.space(2, dl.Orientation.STRAIGHT)
    a, b = dl.Expr.argument(V1, "a"), dl.Expr.argument(V1.dual_space(), "b")
    xa, xb = random_form(V1, 1), random_form(V1.dual_space(), 2)
    P = dl.ComposedFunctional(dl.pair(a, b), [a, b])
    assert P(xa, xb) == pytest.approx(dl.TopologicalPairing(V1)(xa, xb), rel=1e-13)
    assert dl.ComposedFunctional(dl.inner(a, a), [a])(xa) == pytest.approx(dl.InnerProduct(V1)(xa, xa), rel=1e-13)
    c = dl.Expr.argument(V2, "c")
    xc = random_form(V2, 3)
    s = xc.vec.sum()
    assert dl.ComposedFunctional(dl.integral(c), [c])(xc) == pytest.approx(s, rel=1e-13)
    assert dl.ComposedFunctional(dl.sum_of(c), [c])(xc) == pytest.approx(s, rel=1e-13)
    assert dl.ComposedFunctional(dl.max_of(c), [c])(xc) == pytest.approx(xc.vec.max()[1])
    assert dl.ComposedFunctional(dl.min_of(c), [c])(xc) == pytest.approx(xc.vec.min()[1])
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    f = dl.Expr.argument(V0, "f")
    one = V0.zeros()
    one.vec.set(1)
    assert dl.ComposedFunctional(dl.integral(f), [f])(one) == pytest.approx(1, rel=1e-13)


def test_gradient_passes_the_taylor_test_and_matches_the_mass_matrix():
    M = manifold(2, 8, dl.Boundary.NONE)
    V1 = M.space(1, dl.Orientation.STRAIGHT)
    d1 = dl.ExteriorDerivative(V1)
    u = dl.Expr.argument(V1, "u")
    q = pw.exp(d1(u))
    E = 0.5 * dl.inner(u, u) + dl.integral(q) ** 2 - (dl.integral(q) + 3.0).log() + abs(dl.sum_of(d1(u))).tanh()
    F = dl.ComposedFunctional(E, [u], "E")
    assert F.has_exact_gradient and F.num_arguments == 1 and F.domain is V1
    x, v = random_form(V1, 4), random_form(V1, 5)
    r = F.check_gradient(x, v)
    assert r[1] / r[2] > 3.5 and r[2] / r[3] > 3.5
    # (u, u) / 2 has gradient M u.
    H = dl.ComposedFunctional(0.5 * dl.inner(u, u), [u])
    g = V1.dual_space().zeros()
    assert H.value_and_gradient(x, g) == pytest.approx(H(x))
    assert max_diff(g, dl.InnerProduct(V1).mass(x)) < 1e-13 * g.norm("max")
    c = V1.zeros()
    H.covector(x, c)
    assert c.vec.dot(v.vec) == pytest.approx(dl.TopologicalPairing(V1)(v, g), rel=1e-13)


def test_quadratic_forms():
    M = manifold(2, 8, dl.Boundary.NONE)
    V1 = M.space(1, dl.Orientation.STRAIGHT)
    star = dl.HodgeStar(V1, dl.HodgeScheme.GALERKIN)
    assert dl.self_adjoint_defect(star, random_form(V1, 1), random_form(V1, 2)) < 1e-14
    u = dl.Expr.argument(V1, "u")
    x = random_form(V1, 3)
    Q = dl.ComposedFunctional(0.5 * dl.quadratic(u, star(u)), [u])
    P = dl.ComposedFunctional(0.5 * dl.pair(u, star(u)), [u])
    assert Q(x) == pytest.approx(P(x), rel=1e-13)
    g = V1.dual_space().zeros()
    Q.gradient(x, g)
    assert max_diff(g, star(x)) < 1e-13
    with pytest.raises(TypeError):
        dl.quadratic(u, u)


def test_several_arguments_and_multi_forms():
    M = manifold(2, 8, dl.Boundary.NONE)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    V1 = M.space(1, dl.Orientation.STRAIGHT)
    d0 = dl.ExteriorDerivative(V0)
    f, b = dl.Expr.argument(V0, "f"), dl.Expr.argument(V1.dual_space(), "b")
    ff = dl.inner(f, f)
    F = dl.ComposedFunctional(dl.pair(d0(f), b) + ff * ff + ff.maximum(1.0), [f, b])
    assert F.num_arguments == 2 and F.domain is None
    x, v = F.domain_space.zeros(), F.domain_space.zeros()
    x[0], x[1] = random_form(V0, 6), random_form(V1.dual_space(), 7)
    v[0], v[1] = random_form(V0, 8), random_form(V1.dual_space(), 9)
    r = F.check_gradient(x, v)
    assert r[1] / r[2] > 3.5
    g = F.domain_space.dual_space().zeros()
    val = F.value_and_gradient(x, g)
    assert val == pytest.approx(F(x))
    gb = V1.zeros()
    F.gradient([x[0], x[1]], [None, gb])
    assert max_diff(gb, g[1]) < 1e-14


def test_constants_and_errors():
    M = manifold(2, 8)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    V1 = M.space(1, dl.Orientation.STRAIGHT)
    f, u = dl.Expr.argument(V0, "f"), dl.Expr.argument(V1, "u")
    C = dl.ComposedFunctional(dl.ScalarExpr(2.0) * 3.0 + dl.ScalarExpr(0.0).exp(), [f])
    assert dl.ScalarExpr(2.0).is_constant and not dl.integral(f).is_constant
    assert C(random_form(V0, 1)) == 7
    with pytest.raises(TypeError):
        dl.pair(u, u)
    with pytest.raises(TypeError):
        dl.integral(u)
    with pytest.raises(TypeError):
        dl.ComposedFunctional(dl.inner(f, f), [u])
    # The forms of a parameter stay alive with the functional.
    p = random_form(V0, 2)
    P = dl.ComposedFunctional(dl.inner(f, dl.Expr.parameter(p)), [f])
    del p
    assert np.isfinite(P(random_form(V0, 3)))


def test_tangent_and_adjoint_graphs_match_the_sweeps():
    M = manifold(2, 8, dl.Boundary.NONE)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    V1 = M.space(1, dl.Orientation.STRAIGHT)
    d0 = dl.ExteriorDerivative(V0)
    f = dl.Expr.argument(V0, "f")
    y = d0(pw.exp(f) * f + pw.sin(f))
    G = dl.ComposedOperator(y, [f])
    x = random_form(V0, 11)
    v, w = random_form(V0, 12), random_form(V1, 13)
    df, wy = dl.Expr.argument(V0, "df"), dl.Expr.argument(V1, "w")
    T = dl.ComposedOperator(dl.tangent(y, [(f, df)]), [f, df])
    A = dl.ComposedOperator(dl.adjoint(y, wy, [f])[0], [f, wy])
    jv, jtw = V1.zeros(), V0.zeros()
    G.apply_jacobian(x, v, jv)
    G.apply_jacobian_transpose(x, w, jtw)
    assert max_diff(T(x, v), jv) < 1e-12 * (1 + jv.norm("max"))
    assert max_diff(A(x, w), jtw) < 1e-12 * (1 + jtw.norm("max"))


def test_gradient_expression_and_scalar_scaling():
    M = manifold(2, 8, dl.Boundary.NONE)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    d0 = dl.ExteriorDerivative(V0)
    f = dl.Expr.argument(V0, "f")
    F = dl.ComposedFunctional(0.5 * dl.inner(d0(f), d0(f)) + dl.integral(f * f) ** 2, [f])
    x = random_form(V0, 14)
    g = V0.dual_space().zeros()
    F.gradient(x, g)
    Gx = dl.ComposedOperator(F.gradient_expression(0), [f])
    assert max_diff(Gx(x), g) < 1e-12 * (1 + g.norm("max"))
    c = V0.zeros()
    F.covector(x, c)
    C = dl.ComposedOperator(F.covector_expression(0), [f])
    assert max_diff(C(x), c) < 1e-12 * (1 + c.norm("max"))
    # A scalar scaling a form, from either side.
    s = dl.integral(f * f)
    S = dl.ComposedOperator(s * d0(f) + d0(f) * s, [f])
    want = d0(x)
    want *= 2 * dl.ComposedFunctional(s, [f])(x)
    assert max_diff(S(x), want) < 1e-12 * (1 + want.norm("max"))


def test_boundary_data_nodes():
    M = manifold(2, 8, dl.Boundary.NONE, stencil_width=3)
    S0 = M.space(0, dl.Orientation.STRAIGHT)
    T0 = M.space(0, dl.Orientation.TWISTED)  # hosted on the dual complex
    assert S0.complex != T0.complex
    D, P = (T0, S0) if T0.complex == dl.Complex.DUAL else (S0, T0)
    # Natural data: d(with_boundary_values(x, g)) reads g.
    d = dl.ExteriorDerivative(D)
    gb = random_form(D.boundary_space(), 21)
    x = dl.Expr.argument(D, "x")
    G = dl.ComposedOperator(d(dl.with_boundary_values(x, dl.Expr.parameter(gb, "g"))), [x])
    xv = random_form(D, 22)
    xd = xv.copy()
    xd.set_boundary_values(gb)
    assert max_diff(G(xv), d(xd)) < 1e-13
    assert max_diff(G(xv), d(xv)) > 1e-6
    # Exterior values are carried to the operators downstream (inflow data of L_X).
    Xf = M.space(1, dl.Orientation.TWISTED).from_vector_field(lambda *c: (0.7, -0.45), dl.FieldKind.N_MINUS_ONE_FORM)
    Xf.set_exterior_values(Xf.space.from_vector_field(lambda *c: (0.7, -0.45), dl.FieldKind.N_MINUS_ONE_FORM))
    L = dl.LieDerivative(Xf, S0, dl.ExtrusionScheme(dl.Reconstruction.UPWIND))
    e = S0.zeros()
    e.set_exterior_values(lambda *c: 1.0 + 0.5 * c[0])
    y = dl.Expr.argument(S0, "y")
    E = dl.ComposedOperator(L(dl.with_exterior_values(y, dl.Expr.parameter(e, "data"))), [y])
    yv = random_form(S0, 23)
    yd = yv.copy()
    yd.set_exterior_values(e)
    assert yd.has_exterior_values
    assert max_diff(E(yv), L(yd)) < 1e-13
    assert max_diff(E(yv), L(yv)) > 1e-6
    # Essential values: P x + (I - P) g.
    V = P.with_essential([dl.EssentialCondition(region=dl.BoundaryRegion.face(0, dl.Side.LOW))])
    a, g = dl.Expr.argument(V, "a"), dl.Expr.argument(V, "g")
    H = dl.ComposedOperator(dl.with_essential_values(a, g), [a, g])
    assert H.structure == dl.Structure.LINEAR
    av, gv = random_form(V, 24), random_form(V, 25)
    Pj = dl.boundary_projection(V, [dl.BoundaryRegion.face(0, dl.Side.LOW)])
    want = Pj(av)
    want += gv
    want -= Pj(gv)
    assert max_diff(H(av, gv), want) < 1e-14
    assert max_diff(dl.ComposedOperator(dl.with_essential_values(a), [a])(av), Pj(av)) < 1e-14
    with pytest.raises(TypeError):
        dl.with_boundary_values(dl.Expr.argument(P, "p"), dl.Expr.argument(P.boundary_space(), "q"))
    with pytest.raises(TypeError):
        dl.with_natural_values(dl.Expr.argument(D, "z"))


def test_boundary_data_are_differentiable():
    M = manifold(2, 8, dl.Boundary.NONE, stencil_width=3)
    S0 = M.space(0, dl.Orientation.STRAIGHT)
    T0 = M.space(0, dl.Orientation.TWISTED)
    D, P = (T0, S0) if T0.complex == dl.Complex.DUAL else (S0, T0)
    B = D.boundary_space()
    d = dl.ExteriorDerivative(D)
    assert d.reads_boundary_data and d.has_data_transpose and not d.writes_boundary_data
    # Form data algebra: the data parts of tangents and covectors.
    a = random_form(D, 41)
    a.set_boundary_values(random_form(B, 42))
    assert a.has_data and a.data_dot(a) > 0
    b = random_form(D, 43)
    b.add_data(2.0, a)
    assert b.data_dot(a) == pytest.approx(2 * a.data_dot(a), rel=1e-12)
    b.scale_data(0.5).clear_data()
    assert not b.has_data
    # <d x, w> = <x, d^T w> with the natural data of x and the data part of d^T w.
    w = random_form(d.range, 44)
    z = D.zeros()
    d.apply_transpose(w, z)
    lhs = d(a).vec.dot(w.vec)
    assert lhs == pytest.approx(a.vec.dot(z.vec) + a.data_dot(z), rel=1e-11)
    # The boundary data g are a leaf: the adjoint in g is the data part, in the boundary space.
    x, g = dl.Expr.argument(D, "x"), dl.Expr.argument(B, "g")
    we = dl.Expr.argument(d.range, "w")
    A = dl.ComposedOperator(dl.adjoint(d(dl.with_boundary_values(x, g)), we, [x, g])[1], [x, g, we])
    zg = A(random_form(D, 45), random_form(B, 46), w)
    vg = random_form(B, 47)
    xz = D.zeros()
    xz.set_boundary_values(vg)
    assert d(xz).vec.dot(w.vec) == pytest.approx(vg.vec.dot(zg.vec), rel=1e-11)
    # Essential data as a leaf, and the residual the solvers solve.
    V = P.with_essential([dl.EssentialCondition(dl.BoundaryRegion.all(), lambda *c: 1.0 + 0.5 * c[0])])
    gv = dl.essential_data(V)
    u, ge = dl.Expr.argument(V, "u"), dl.Expr.argument(V, "g")
    assert max_diff(gv, dl.ComposedOperator(dl.with_essential_values(u), [u])(V.zeros())) == 0
    R = dl.ComposedOperator(dl.constrained_residual(dl.ComposedOperator(u * u * u, [u]), u, ge), [u, ge])
    uv = random_form(V, 48)
    r = R(uv, gv)
    Pj = dl.boundary_projection(V, [dl.BoundaryRegion.all()])
    con = uv.copy()
    con -= gv
    con -= Pj(con)
    want = Pj(dl.ComposedOperator(dl.with_essential_values(u, ge) ** 3, [u, ge])(uv, gv))
    want += con
    assert max_diff(r, want) < 1e-12 * (1 + want.norm("max"))


def test_boundary_pairings_as_scalars():
    M = manifold(2, 8, dl.Boundary.NONE, stencil_width=3)
    S0 = M.space(0, dl.Orientation.STRAIGHT)
    T0 = M.space(0, dl.Orientation.TWISTED)
    P = S0 if S0.complex == dl.Complex.PRIMAL else T0
    B = P.boundary_space()
    a, b, c = dl.Expr.argument(P, "a"), dl.Expr.argument(B.dual_space(), "b"), dl.Expr.argument(P, "c")
    xa, xb, xc = random_form(P, 31), random_form(B.dual_space(), 32), random_form(P, 33)
    F = dl.ComposedFunctional(dl.boundary_pair(a, b), [a, b])
    assert F(xa, xb) == pytest.approx(dl.BoundaryTopologicalPairing(P)(xa, xb), rel=1e-12)
    H = dl.ComposedFunctional(dl.boundary_inner(a, c), [a, c])
    assert H(xa, xc) == pytest.approx(dl.BoundaryInnerProduct(P)(xa, xc), rel=1e-12)
