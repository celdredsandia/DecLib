"""Python interface tests."""

import math

import numpy as np
import pytest
from petsc4py import PETSc

import declib as dl

from parallel import add_at, dense, gather, serial_topology

MAPPINGS = [dl.GridMapping.straight_on_primal(), dl.GridMapping.twisted_on_primal()]


def manifold(n, N, boundary=dl.Boundary.PERIODIC, mapping=None):
    topo = dl.StagTopology((N,) * n, boundary=boundary)
    geom = dl.RectilinearGeometry(topo)
    return dl.DiscreteManifold(topo, geom, mapping)


def random_form(space, seed=0):
    f = space.zeros()
    rng = np.random.default_rng(seed)
    f.vec.setArray(rng.uniform(-1, 1, space.local_size))
    return f


def test_topology_counts():
    topo = dl.StagTopology((4, 4), boundary=dl.Boundary.GHOSTED)
    assert topo.dimension == 2
    assert topo.num_global(dl.CellSet(dl.Complex.PRIMAL, 0)) == 25
    assert topo.num_global(dl.CellSet(dl.Complex.PRIMAL, 1)) == 40
    B = topo.incidence(dl.CellSet(dl.Complex.PRIMAL, 1))
    assert B.getSize() == (25, 40)


def test_rectilinear_geometry():
    topo = dl.StagTopology((4, 5, 6), boundary=(dl.Boundary.GHOSTED, dl.Boundary.PERIODIC, dl.Boundary.GHOSTED))
    geom = dl.RectilinearGeometry(topo, lengths=(1.0, 0.5, 3.0), origin=(0.0, -1.0, 2.0))
    assert geom.lengths == (1.0, 0.5, 3.0) and geom.origin == (0.0, -1.0, 2.0)
    assert [geom.spacing(a) for a in range(3)] == pytest.approx([0.25, 0.1, 0.5])
    L = dl.AxisLayout
    assert geom.layout == (L.UNIFORM_PRIMAL,) * 3
    assert geom.is_orthogonal
    # Ignored on a periodic axis; h = L / (N + 1) with uniform dual cells on a bounded one.
    assert dl.RectilinearGeometry(topo, layout=("uniform_primal", "uniform_dual", "uniform_primal")).layout[1] == "uniform_primal"
    gd = dl.RectilinearGeometry(topo, lengths=(1.0, 0.5, 3.0), layout=(L.UNIFORM_DUAL, L.UNIFORM_PRIMAL, L.UNIFORM_DUAL))
    assert gd.layout == ("uniform_dual", "uniform_primal", "uniform_dual")
    assert all(isinstance(u, L) for u in gd.layout)
    assert [gd.spacing(a) for a in range(3)] == pytest.approx([0.2, 0.1, 3.0 / 7])
    with pytest.raises(ValueError):
        dl.RectilinearGeometry(topo, layout=("uniform_primal", "middle", "uniform_primal"))
    with pytest.raises(ValueError):
        dl.RectilinearGeometry(topo, layout=("uniform_primal",) * 2)
    # The shifted layouts keep h = L / N and need 6 cells on a bounded axis.
    gs = dl.RectilinearGeometry(topo, lengths=(1.0, 0.5, 3.0), layout=("uniform_primal", "shifted_dual", "shifted_both"))
    assert gs.layout == (L.UNIFORM_PRIMAL, L.UNIFORM_PRIMAL, L.SHIFTED_BOTH)
    assert [gs.spacing(a) for a in range(3)] == pytest.approx([0.25, 0.1, 0.5])
    with pytest.raises(Exception, match="6 cells"):
        dl.RectilinearGeometry(topo, layout=("shifted_dual", "uniform_primal", "uniform_primal"))
    # The dual n-cells tile the box.
    M = dl.DiscreteManifold(topo, geom)
    star = dl.HodgeStar(M.space(0, dl.Orientation.STRAIGHT))
    ones = star.domain.zeros()
    ones.vec.set(1.0)
    assert star(ones).vec.sum() == pytest.approx(1.5)
    # So do they with uniform dual cells, and so do the primal n-cells.
    Md = dl.DiscreteManifold(topo, gd)
    for o in (dl.Orientation.STRAIGHT, dl.Orientation.TWISTED):
        star = dl.HodgeStar(Md.space(0, o))
        ones = star.domain.zeros()
        ones.vec.set(1.0)
        assert star(ones).vec.sum() == pytest.approx(1.5)
    # Proxies read the cells' positions: exact for an affine field at the dual
    # vertices, the boundary ones h from the walls included.
    def affine(x, y, z):
        return 1.0 + 2.0 * x - 0.5 * y + 0.25 * z

    R = dl.ProxyReconstruction(Md.space(3, dl.Orientation.STRAIGHT), dl.FieldKind.COMPONENTS)
    got = R(Md.space(3, dl.Orientation.STRAIGHT).from_function(affine))
    assert np.allclose(got.to_numpy(), R.range.from_function(affine).to_numpy(), atol=1e-12)


def test_spaces_are_cached_and_typed():
    M = manifold(2, 4)
    V = M.space(1, dl.Orientation.STRAIGHT)
    assert M.space(1, dl.Orientation.STRAIGHT) is V
    assert V.dual_space().type == dl.FormType(1, dl.Orientation.TWISTED)
    assert V.complex is dl.Complex.PRIMAL
    M2 = manifold(2, 4, mapping=dl.GridMapping.twisted_on_primal())
    assert M2.space(1, dl.Orientation.STRAIGHT).complex is dl.Complex.DUAL


@pytest.mark.parametrize("mapping", MAPPINGS)
@pytest.mark.parametrize("n", [1, 2, 3])
def test_d_squared_is_zero(n, mapping):
    M = manifold(n, 4, boundary=dl.Boundary.GHOSTED, mapping=mapping)
    for k in range(n - 1):
        d0 = dl.ExteriorDerivative(M.space(k, dl.Orientation.STRAIGHT))
        d1 = dl.ExteriorDerivative(d0.range)
        assert (d1 @ d0)(random_form(d0.domain)).norm("max") < 1e-13


@pytest.mark.parametrize("n", [1, 2, 3])
def test_star_star(n):
    M = manifold(n, 4)
    for k in range(n + 1):
        s = dl.HodgeStar(M.space(k, dl.Orientation.STRAIGHT))
        s2 = dl.HodgeStar(s.range)
        x = random_form(s.domain)
        y = s2(s(x))
        y.axpy(-(-1) ** (k * (n - k)), x)
        assert y.norm("max") < 1e-13


def test_shell_and_assembled_agree():
    M = manifold(2, 6, boundary=dl.Boundary.GHOSTED)
    L = dl.hodge_laplacian(M.space(1, dl.Orientation.STRAIGHT))
    x = random_form(L.domain)
    y = L(x)
    A, S = L.assemble(), L.shell()
    ya, ys = A.createVecLeft(), S.createVecLeft()
    A.mult(x.vec, ya)
    S.mult(x.vec, ys)
    assert np.allclose(ya.getArray(), y.to_numpy(), atol=1e-11)
    assert np.allclose(ys.getArray(), y.to_numpy(), atol=1e-11)


def test_pairing_adjoint():
    M = manifold(3, 4, boundary=dl.Boundary.GHOSTED)
    d = dl.ExteriorDerivative(M.space(1, dl.Orientation.STRAIGHT))
    P_range, P_domain = dl.TopologicalPairing(d.range), dl.TopologicalPairing(d.domain)
    x = random_form(d.domain, 1)
    b = random_form(P_range.right, 2)
    assert P_range(d(x), b) == pytest.approx(P_domain(x, d.pairing_adjoint()(b)), abs=1e-12)


def test_algebra_and_type_errors():
    M = manifold(2, 4)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    d = dl.ExteriorDerivative(V0)
    with pytest.raises(TypeError):
        d @ d
    I = dl.identity(V0)
    L = dl.hodge_laplacian(V0)
    x = random_form(V0)
    lhs = (L + 2.0 * I)(x)
    rhs = L(x)
    rhs.axpy(2.0, x)
    lhs -= rhs
    assert lhs.norm("max") < 1e-12
    with pytest.raises(TypeError):
        dl.Wedge(V0, V0.dual_space(), dl.CupProduct())


@pytest.mark.parametrize("mapping", MAPPINGS)
def test_hodge_laplacian_second_order(mapping):
    def error(N):
        M = manifold(2, N, mapping=mapping)
        V = M.space(1, dl.Orientation.STRAIGHT)
        lam = 4 * math.pi**2 * 2

        def w(x, y):
            return (math.sin(2 * math.pi * (x + y)), math.cos(2 * math.pi * (x - y)))

        def lw(x, y):
            return tuple(lam * c for c in w(x, y))

        y = dl.hodge_laplacian(V)(V.from_function(w, kind=dl.FieldKind.ONE_FORM))
        exact = V.from_function(lw, kind=dl.FieldKind.ONE_FORM)
        e = y.copy()
        e -= exact
        return e.norm("max") / exact.norm("max")

    rate = math.log2(error(16) / error(32))
    assert rate > 1.9


def test_poisson_with_essential_conditions():
    def u(x, y):
        return math.sin(math.pi * x + 0.5) * math.sin(math.pi * y + 0.5)

    def error(N):
        M = manifold(2, N, boundary=dl.Boundary.GHOSTED)
        V = M.space(0, dl.Orientation.STRAIGHT).with_essential([dl.EssentialCondition(dl.BoundaryRegion.all(), u)])
        A = dl.hodge_laplacian(V).assemble()
        b = V.from_function(lambda x, y: 2 * math.pi**2 * u(x, y))
        x = V.zeros()
        dl.apply_essential(V, A, x, b)
        ksp = PETSc.KSP().create()
        ksp.setOperators(A)
        ksp.setTolerances(rtol=1e-12)
        ksp.solve(b.vec, x.vec)
        assert ksp.getConvergedReason() > 0
        exact = V.from_function(u)
        x -= exact
        return x.norm("max")

    assert math.log2(error(16) / error(32)) > 1.8


@pytest.mark.parametrize("mapping", MAPPINGS)
def test_hodge_laplacian_essential_one_form(mapping):
    # u = (cos(pi x) sin(pi y), sin(pi x) cos(pi y)): tr u = 0 and tr delta u = 0
    # on every face of the unit square, -lap u = 2 pi^2 u.
    o = dl.Orientation.STRAIGHT if mapping == dl.GridMapping.straight_on_primal() else dl.Orientation.TWISTED

    def u(x, y):
        return (math.cos(math.pi * x) * math.sin(math.pi * y), math.sin(math.pi * x) * math.cos(math.pi * y))

    def error(N):
        M = manifold(2, N, boundary=dl.Boundary.GHOSTED, mapping=mapping)
        V = M.space(1, o).with_essential([dl.EssentialCondition(dl.BoundaryRegion.all())])
        A = dl.hodge_laplacian(V).assemble()
        b = V.from_function(lambda x, y: tuple(2 * math.pi**2 * c for c in u(x, y)), kind=dl.FieldKind.ONE_FORM)
        x = V.zeros()
        dl.apply_essential(V, A, x, b)
        ksp = PETSc.KSP().create()
        ksp.setOperators(A)
        ksp.setType("gmres")
        ksp.setTolerances(rtol=1e-12)
        ksp.solve(b.vec, x.vec)
        assert ksp.getConvergedReason() > 0
        exact = V.from_function(u, kind=dl.FieldKind.ONE_FORM)
        x -= exact
        return x.norm("max") / exact.norm("max")

    assert math.log2(error(16) / error(32)) > 1.8


def test_boundary_projection():
    M = manifold(2, 6, boundary=dl.Boundary.GHOSTED)
    V = M.space(1, dl.Orientation.STRAIGHT)
    P = dl.boundary_projection(V, [dl.BoundaryRegion.face(0, dl.Side.LOW)])
    x = random_form(V)
    px = P(x)
    ppx = P(px)
    ppx -= px
    assert ppx.norm("max") == 0
    idx = V.boundary_indices(dl.BoundaryRegion.face(0, dl.Side.LOW)).getIndices()
    on_face = V.zeros()
    on_face.vec.setValues(idx, np.ones(len(idx)))
    on_face.vec.assemble()
    on_face = gather(on_face) == 1.0
    assert on_face.any() and np.all(gather(px)[on_face] == 0)
    with pytest.raises(TypeError):
        dl.boundary_projection(M.space(0, dl.Orientation.TWISTED), [dl.BoundaryRegion.all()])


def test_krylov_inverse():
    M = manifold(2, 8, boundary=dl.Boundary.GHOSTED)
    V = M.space(2, dl.Orientation.STRAIGHT)
    A = dl.hodge_laplacian(V) + dl.identity(V)
    b = random_form(V)
    x = dl.inverse(A, rtol=1e-12)(b)
    r = A(x)
    r -= b
    assert r.norm("max") < 1e-8


@pytest.mark.parametrize("mapping", MAPPINGS)
def test_cup_product_leibniz(mapping):
    M = manifold(2, 5, mapping=mapping)
    V0, V1 = M.space(0, dl.Orientation.STRAIGHT), M.space(1, dl.Orientation.STRAIGHT)
    w = dl.Wedge(V0, V1, dl.CupProduct())
    a, b = random_form(V0, 1), random_form(V1, 2)
    lhs = dl.ExteriorDerivative(w.range)(w(a, b))
    rhs = dl.Wedge(V1, V1, dl.CupProduct())(dl.ExteriorDerivative(V0)(a), b)
    rhs.axpy(1.0, dl.Wedge(V0, V1.manifold.space(2, dl.Orientation.STRAIGHT), dl.CupProduct())(
        a, dl.ExteriorDerivative(V1)(b)))
    lhs -= rhs
    assert lhs.norm("max") < 1e-12


@pytest.mark.parametrize("mapping", MAPPINGS)
@pytest.mark.parametrize("boundary", [dl.Boundary.PERIODIC, dl.Boundary.GHOSTED])
def test_adjoint_cup_frobenius_and_leibniz(mapping, boundary):
    M = manifold(2, 5, boundary=boundary, mapping=mapping)
    S0, S1 = M.space(0, dl.Orientation.STRAIGHT), M.space(1, dl.Orientation.STRAIGHT)
    T1 = M.space(1, dl.Orientation.TWISTED)
    s = dl.AdjointCup()
    assert s.name == "adjoint-cup" and s.exact_frobenius
    w = dl.Wedge(S1, T1, s)
    assert w.range.type.orientation == dl.Orientation.TWISTED and w.range.type.degree == 2
    a, b, c = random_form(S0, 1), random_form(S1, 2), random_form(T1, 3)
    # <a, b ^ c> = <a cup b, c>
    cup = dl.Wedge(S0, S1, dl.CupProduct(symmetrized=True))
    lhs = dl.TopologicalPairing(S0)(a, w(b, c))
    rhs = dl.TopologicalPairing(cup.range)(cup(a, b), c)
    assert abs(lhs - rhs) < 1e-12 * (1 + abs(rhs))
    # d(a ^ c) = da ^ c + a ^ dc~
    wa = dl.Wedge(S0, T1, s)
    left = dl.ExteriorDerivative(wa.range)(wa(a, c))
    right = dl.Wedge(S1, T1, s)(dl.ExteriorDerivative(S0)(a), c)
    dc = dl.ExteriorDerivative(T1)(c)
    right.axpy(1.0, dl.Wedge(S0, dc.space, s)(a, dc))
    left -= right
    assert left.norm("max") < 1e-12
    # twisted first: c ^ b = -b ^ c for two 1-forms
    cb = dl.Wedge(T1, S1, s)(c, b)
    cb.axpy(1.0, w(b, c))
    assert cb.norm("max") < 1e-12
    none = dl.AdjointCup(symmetrized=False, boundary_values=dl.BoundaryValues.NONE)
    assert none.name == "adjoint-cup-plain"
    if boundary == dl.Boundary.PERIODIC:
        dl.Wedge(S1, T1, none)(b, c)
    else:
        with pytest.raises(TypeError):
            dl.Wedge(S1, T1, none)


@pytest.mark.parametrize("mapping", MAPPINGS)
@pytest.mark.parametrize("boundary", [dl.Boundary.PERIODIC, dl.Boundary.GHOSTED])
def test_whitney_cup_identities(mapping, boundary):
    M = manifold(2, 5, boundary=boundary, mapping=mapping)
    T0, T1 = M.space(0, dl.Orientation.TWISTED), M.space(1, dl.Orientation.TWISTED)
    s = dl.WhitneyCup()
    assert s.name == "whitney-cup" and s.exact_frobenius and s.exact_leibniz
    w = dl.Wedge(T1, T1, s)
    assert w.range.type.orientation == dl.Orientation.STRAIGHT and w.range.type.degree == 2
    a, b, c = random_form(T0, 1), random_form(T1, 2), random_form(T1, 3)
    # <a ^ b, c> = <a, b ^ c>
    wab = dl.Wedge(T0, T1, s)
    lhs = dl.TopologicalPairing(wab.range)(wab(a, b), c)
    rhs = dl.TopologicalPairing(T0)(a, w(b, c))
    assert abs(lhs - rhs) < 1e-12 * (1 + abs(rhs))
    # d(a ^ b) = da ^ b + a ^ db
    left = dl.ExteriorDerivative(wab.range)(wab(a, b))
    da, db = dl.ExteriorDerivative(T0)(a), dl.ExteriorDerivative(T1)(b)
    right = dl.Wedge(T1, T1, s)(da, b)
    right.axpy(1.0, dl.Wedge(T0, db.space, s)(a, db))
    left -= right
    assert left.norm("max") < 1e-12
    # graded commutativity: c ^ b = -b ^ c for two 1-forms
    cb = w(c, b)
    cb.axpy(1.0, w(b, c))
    assert cb.norm("max") < 1e-12
    dl.Wedge(T1, T1, dl.WhitneyCup(boundary_values=dl.BoundaryValues.NONE))(b, c)
    with pytest.raises(TypeError):
        dl.Wedge(M.space(1, dl.Orientation.STRAIGHT), T1, s)


@pytest.mark.parametrize("mapping", MAPPINGS)
@pytest.mark.parametrize("boundary", [dl.Boundary.PERIODIC, dl.Boundary.GHOSTED])
def test_trisk_identities(mapping, boundary):
    M = manifold(2, 6, boundary=boundary, mapping=mapping)
    S1, T1, T2 = (M.space(1, dl.Orientation.STRAIGHT), M.space(1, dl.Orientation.TWISTED),
                  M.space(2, dl.Orientation.TWISTED))
    R, W = dl.TriskR(T2), dl.TriskW(T1)
    assert R.range.type.orientation == dl.Orientation.STRAIGHT and W.range.type.degree == 1
    # PV compatibility d W F = R d F; with twisted_on_primal the walls carry no flux.
    F = random_form(T1, 1)
    if mapping == dl.GridMapping.twisted_on_primal() and boundary == dl.Boundary.GHOSTED:
        idx = T1.boundary_indices(dl.BoundaryRegion.all()).getIndices()
        F.vec.setValues(idx, np.zeros(len(idx)))
        F.vec.assemble()
    left = dl.ExteriorDerivative(S1)(W(F))
    left -= R(dl.ExteriorDerivative(T1)(F))
    assert left.norm("max") < 1e-12
    # W is antisymmetric in the pairing.
    assert abs(dl.TopologicalPairing(S1)(W(F), F)) < 1e-12
    # The mass flux is the derivative of the kinetic energy.
    K, MF = dl.KineticEnergy(S1), dl.MassFlux(S1)
    h, u, v = random_form(T2, 2), random_form(S1, 3), random_form(S1, 4)
    he = MF.edge_depth(h)
    assert he.space.type == T1.type
    depth = T2.zeros()
    depth.vec.pointwiseDivide(h.vec, _measures(T2).vec)
    lhs = depth.vec.dot(K.jacobian(u)(v).vec)
    rhs = dl.TopologicalPairing(S1)(v, MF(h, u))
    assert abs(lhs - rhs) < 1e-12 * (1 + abs(lhs))
    # Phi integrates to the pairing, and q = 1 when eta = R h.
    phi = dl.TriskPhi(S1)
    assert abs(phi(u, F).vec.sum() - dl.TopologicalPairing(S1)(u, F)) < 1e-12
    hp = _measures(T2)
    q = dl.trisk_potential_vorticity(R(hp), hp, R)
    q.vec.shift(-1.0)
    assert q.norm("max") < 1e-13
    with pytest.raises(TypeError):
        dl.TriskR(S1)
    with pytest.raises(TypeError):
        dl.TriskW(M.space(1, dl.Orientation.STRAIGHT))


@pytest.mark.parametrize("mapping", MAPPINGS)
@pytest.mark.parametrize("boundary", [dl.Boundary.PERIODIC, dl.Boundary.GHOSTED])
def test_trisk_kinetic_energy_variants(mapping, boundary):
    M = manifold(2, 6, boundary=boundary, mapping=mapping)
    S1, T1, T2 = (M.space(1, dl.Orientation.STRAIGHT), M.space(1, dl.Orientation.TWISTED),
                  M.space(2, dl.Orientation.TWISTED))
    A = dl.TriskW(T1) @ dl.HodgeStar(S1)
    terms = [(0.5, None), (0.25, A)]
    h, u, v = random_form(T2, 2), random_form(S1, 3), random_form(S1, 4)
    depth = T2.zeros()
    depth.vec.pointwiseDivide(h.vec, _measures(T2).vec)
    for p in (dl.PhiScheme.BLENDED, dl.PhiScheme.HOLLINGSWORTH, dl.PhiScheme.CUSTOM):
        t = terms if p == dl.PhiScheme.CUSTOM else None
        K, MF = dl.KineticEnergy(S1, p, terms=t), dl.MassFlux(S1, p, terms=t)
        assert K(u).vec.min()[1] > -1e-15
        lhs = depth.vec.dot(K.jacobian(u)(v).vec)
        rhs = dl.TopologicalPairing(S1)(v, MF(h, u))
        assert abs(lhs - rhs) < 1e-11 * (1 + abs(lhs))
    # Custom is the weighted sum of the energies of the mapped velocities.
    K0 = dl.KineticEnergy(S1)
    expect = 0.5 * K0(u)
    expect += 0.25 * K0(A(u))
    diff = dl.KineticEnergy(S1, dl.PhiScheme.CUSTOM, terms=terms)(u)
    diff -= expect
    assert diff.norm("max") < 1e-13
    # The blend is linear: alpha = 1 is the combinatorial Phi.
    diff = dl.KineticEnergy(S1, dl.PhiScheme.BLENDED, blend=1.0)(u)
    diff -= K0(u)
    assert diff.norm("max") < 1e-14
    blended = dl.KineticEnergy(S1, dl.PhiScheme.BLENDED, blend=0.25)(u)
    assert abs(blended.vec.sum() - 0.5 * dl.TopologicalPairing(S1)(u, dl.HodgeStar(S1)(u))) < 1e-12
    # A constant depth has ratio 1 with the blended edge depth.
    hc = _measures(T2)
    hc.vec.scale(2.0)
    F = dl.MassFlux(S1, dl.PhiScheme.BLENDED, blend=0.5)(hc, u)
    ratio = dl.MassFluxRatio(hc, F, dl.DepthReconstruction.UPWIND, phi=dl.PhiScheme.BLENDED, blend=0.5).ratio()
    ratio.vec.shift(-1.0)
    assert ratio.norm("max") < 1e-13
    with pytest.raises(TypeError):
        dl.TriskPhi(S1, dl.PhiScheme.HOLLINGSWORTH)
    with pytest.raises(TypeError):
        dl.KineticEnergy(S1, dl.PhiScheme.CUSTOM)
    with pytest.raises(TypeError):
        dl.KineticEnergy(S1, dl.PhiScheme.BLENDED, blend=2.0)
    with pytest.raises(TypeError):
        dl.MassFlux(S1, dl.PhiScheme.HOLLINGSWORTH, star=dl.HodgeStar(S1, dl.HodgeOptions.galerkin()))


def _hollingsworth_growth(mapping, K, MF, Q, c, f0, angle, N=6):
    """max Re(lambda) dx / U of the height-coordinate shallow water equations
    linearized about the uniform flow U = 1 at ``angle`` on a periodic N x N
    grid: h_t = -d~ F(h, u), u_t = -Q(q) F(H, u) - d0 B, q = (d u + f) / (R H),
    B = (K(u) + g h) / |c|, gravity wave speed c, f in units of U / dx. The
    tendencies are linear in h and quadratic in u, so central differences
    give the Jacobian exactly."""
    topo = dl.StagTopology((N, N), boundary=dl.Boundary.PERIODIC)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo), mapping)
    S0, S1, S2 = (M.space(k, dl.Orientation.STRAIGHT) for k in range(3))
    T1, T2 = M.space(1, dl.Orientation.TWISTED), M.space(2, dl.Orientation.TWISTED)
    K, MF, Q = K(S1), MF(S1), Q(T1)
    R, d0, d1, dt1 = dl.TriskR(T2), dl.ExteriorDerivative(S0), dl.ExteriorDerivative(S1), dl.ExteriorDerivative(T1)
    meas = dl.trisk_cell_measures(T2)
    g = c * c
    f = S2.from_function(lambda x, y: f0 * N)
    u0 = S1.from_function(lambda x, y: (math.cos(angle), math.sin(angle)), kind=dl.FieldKind.ONE_FORM)

    def tendency(h, u):
        q = dl.trisk_potential_vorticity(d1(u) + f, meas, R)
        kg = K(u)
        kg.axpy(g, h)
        B = S0.zeros()
        B.vec.pointwiseDivide(kg.vec, meas.vec)
        ut = -(Q(q, MF(meas, u)) + d0(B))
        return np.concatenate([-gather(dt1(MF(h, u))), gather(ut)])

    nh, nu = meas.vec.getSize(), u0.vec.getSize()
    J = np.zeros((nh + nu, nh + nu))
    for j in range(nh + nu):
        col = []
        for s in (1.0, -1.0):
            h, u = meas.copy(), u0.copy()
            v, i = (h.vec, j) if j < nh else (u.vec, j - nh)
            add_at(v, i, s * 1e-3)
            col.append(tendency(h, u))
        J[:, j] = (col[0] - col[1]) / 2e-3
    return np.linalg.eigvals(J).real.max() / N


@pytest.mark.parametrize("mapping", MAPPINGS)
def test_trisk_hollingsworth_stability(mapping):
    # Bell, Peixoto and Thuburn (2017): with the non depth-weighted vorticity
    # flux, the energy-conserving Q grows near the grid scale with the cell
    # kinetic energy; the Hollingsworth energy with cross weight 1/4 (matched
    # to the vorticity averaging of Q) is neutrally stable, HKRB's 1/3 and the
    # blended energy only slow the growth.
    H, C = dl.PhiScheme.HOLLINGSWORTH, dl.PhiScheme.COMBINATORIAL
    ec, acc = dl.QScheme.ENERGY_CONSERVING, dl.QScheme.ACCURATE

    def energy(scheme, **kw):
        return (lambda S1: dl.KineticEnergy(S1, scheme, **kw)), (lambda S1: dl.MassFlux(S1, scheme, **kw))

    def q(scheme):
        return lambda T1: dl.TriskQ(T1, scheme)

    for c, f0, angle in ((0.1, 0.5, 0.0), (1.0, 0.5, 0.3)):
        comb = _hollingsworth_growth(mapping, *energy(C), q(ec), c, f0, angle)
        assert comb > 1e-2
        assert abs(_hollingsworth_growth(mapping, *energy(H), q(ec), c, f0, angle)) < 1e-10
        hkrb = _hollingsworth_growth(mapping, *energy(H, cross_weight=1 / 3), q(ec), c, f0, angle)
        assert 1e-3 < hkrb < comb
        blended = _hollingsworth_growth(mapping, *energy(dl.PhiScheme.BLENDED), q(ec), c, f0, angle)
        assert 1e-3 < blended < comb
        # The accurate Q (q_e W) is stable with the cell kinetic energy.
        assert abs(_hollingsworth_growth(mapping, *energy(C), q(acc), c, f0, angle)) < 1e-10
    # Without rotation every kinetic energy is neutral.
    assert abs(_hollingsworth_growth(mapping, *energy(C), q(ec), 0.1, 0.0, 0.0)) < 1e-10


@pytest.mark.parametrize("mapping", MAPPINGS)
@pytest.mark.parametrize("boundary", [dl.Boundary.PERIODIC, dl.Boundary.GHOSTED])
def test_trisk_q(mapping, boundary):
    topo = dl.StagTopology((8, 8), boundary=boundary, stencil_width=3)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo), mapping)
    S1, T1, T0 = (M.space(1, dl.Orientation.STRAIGHT), M.space(1, dl.Orientation.TWISTED),
                  M.space(0, dl.Orientation.TWISTED))
    F, G, u = random_form(T1, 1), random_form(T1, 2), random_form(S1, 3)
    if mapping == dl.GridMapping.twisted_on_primal() and boundary == dl.Boundary.GHOSTED:
        idx = T1.boundary_indices(dl.BoundaryRegion.all()).getIndices()
        for f in (F, G):
            f.vec.setValues(idx, np.zeros(len(idx)))
            f.vec.assemble()
    one = T0.zeros()
    one.vec.set(1.0)
    if mapping == dl.GridMapping.straight_on_primal() and boundary == dl.Boundary.GHOSTED:
        one.set_boundary_values(dl.BoundaryRegion.all(), lambda x, y: 1.0)
    W = dl.TriskW(T1)
    pairing = dl.TopologicalPairing(S1)
    q = random_form(T0, 4)
    for edge in dl.QEdgeReconstruction:
        Q = dl.TriskQ(T1, wall_rule=dl.QWallRule.LOOP_MEAN, edge=edge, velocity=u)
        # Q(1) = W and antisymmetry.
        diff = Q(one, F)
        diff -= W(F)
        assert diff.norm("max") < 1e-12
        assert abs(pairing(Q(q, F), G) + pairing(Q(q, G), F)) < 1e-12
        assert Q.edge_values(one).space.type == S1.type
        assert (Q.linearization(q, F)(q) - Q(q, F)).norm("max") < 1e-13
        d = Q.velocity_derivative(q, F)
        assert (d is None) == (edge != dl.QEdgeReconstruction.APVM)
    # Centered edge values on longer lines: antisymmetric, Q(1) = W, not those of order 2.
    for order in (4, 6):
        Q = dl.TriskQ(T1, wall_rule=dl.QWallRule.LOOP_MEAN, centered_order=order)
        diff = Q(one, F)
        diff -= W(F)
        assert diff.norm("max") < 1e-12
        assert abs(pairing(Q(q, F), G) + pairing(Q(q, G), F)) < 1e-12
        diff = Q(q, F)
        diff -= dl.TriskQ(T1, wall_rule=dl.QWallRule.LOOP_MEAN)(q, F)
        assert diff.norm("max") > 1e-6
    # WENO with weights that are continuous in the velocity: a velocity derivative, checked by differences.
    Q = dl.TriskQ(T1, wall_rule=dl.QWallRule.LOOP_MEAN, edge=dl.QEdgeReconstruction.WENO, velocity=u,
                  weno_upwind=dl.QWenoUpwind.SMOOTH)
    diff = Q(one, F)
    diff -= W(F)
    assert diff.norm("max") < 1e-12
    du, eps = random_form(S1, 5), 1e-6
    want = Q.velocity_derivative(q, F)(du)
    u.vec.axpy(eps, du.vec)
    fd = Q(q, F)
    u.vec.axpy(-2 * eps, du.vec)
    fd -= Q(q, F)
    fd.vec.scale(1 / (2 * eps))
    u.vec.axpy(eps, du.vec)
    assert (fd - want).norm("max") < 1e-5 * (1 + want.norm("max"))
    with pytest.raises(TypeError):
        dl.TriskQ(T1, edge=dl.QEdgeReconstruction.APVM)
    with pytest.raises(TypeError):
        dl.TriskQ(T1, centered_order=3)
    with pytest.raises(TypeError):
        dl.TriskQ(S1)


@pytest.mark.parametrize("mapping", MAPPINGS)
@pytest.mark.parametrize("boundary", [dl.Boundary.PERIODIC, dl.Boundary.GHOSTED])
def test_trisk_edge_bounds(mapping, boundary):
    topo = dl.StagTopology((8, 8), boundary=boundary, stencil_width=3)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo), mapping)
    S1, T0, T1, T2 = (M.space(1, dl.Orientation.STRAIGHT), M.space(0, dl.Orientation.TWISTED),
                      M.space(1, dl.Orientation.TWISTED), M.space(2, dl.Orientation.TWISTED))
    F, G, q, dq = random_form(T1, 1), random_form(T1, 2), random_form(T0, 3), random_form(T0, 4)
    if mapping == dl.GridMapping.twisted_on_primal() and boundary == dl.Boundary.GHOSTED:
        idx = T1.boundary_indices(dl.BoundaryRegion.all()).getIndices()
        for f in (F, G):
            f.vec.setValues(idx, np.zeros(len(idx)))
            f.vec.assemble()
    meas = dl.trisk_cell_measures(T2)
    # The thickness: random and nonnegative, with dry cells. A step at the limit kappa dt (volume out) = |c|.
    h = random_form(T2, 5)
    h.vec.array = np.maximum(h.vec.array, 1e-6) * meas.vec.array
    d = dl.ExteriorDerivative(T1)
    volume = F.copy()  # the volume flux; the mass flux is it times the edge depth
    mass = F.copy()
    mass.vec.pointwiseMult(volume.vec, dl.MassFlux(S1).edge_depth(h).vec)
    # The volume out of a cell: the half sum of |d| |volume| and d volume.
    A = d.assemble("aij")
    ia, ja, values = A.getValuesCSR()
    A.setValuesCSR(ia, ja, np.abs(values))
    A.assemble()
    size = volume.copy()
    size.vec.abs()
    out = d(volume)
    A.multAdd(size.vec, out.vec, out.vec)
    out.vec.pointwiseDivide(out.vec, meas.vec)
    dt = 1 / out.vec.max()[1]  # kappa = 2 times the half of the sum

    def least(bound):
        r = dl.MassFluxRatio(h, mass, dl.DepthReconstruction.WENO, bound=bound)
        new = h.copy()
        new.axpy(-dt, d(r(mass)))
        return new.vec.min()[1]

    assert least(dl.EdgeBound.POSITIVE) > -1e-14
    assert least(dl.EdgeBoundOptions(kappa=1.0, neighbourhood=dl.RatioNeighbourhood.STAR)) > -1e-14
    assert least(dl.EdgeBound.NONE) < -1e-6

    # The potential vorticity: antisymmetric and linear in the flux, derivatives of the active branch.
    Q = dl.TriskQ(T1, edge=dl.QEdgeReconstruction.WENO, velocity=random_form(S1, 6), bound=dl.EdgeBound.LOCAL, flux=F)
    free = dl.TriskQ(T1, edge=dl.QEdgeReconstruction.WENO, velocity=random_form(S1, 6))
    pairing = dl.TopologicalPairing(S1)
    assert abs(pairing(Q(q, F), G) + pairing(Q(q, G), F)) < 1e-12
    assert (Q(q, F) - free(q, F)).norm("max") > 1e-6
    eps = 1e-6
    want = Q.piecewise_jacobian_left(q, F)(dq)
    plus, minus = q.copy(), q.copy()
    plus.axpy(eps, dq)
    minus.axpy(-eps, dq)
    fd = Q(plus, F) - Q(minus, F)
    fd.vec.scale(1 / (2 * eps))
    assert (fd - want).norm("max") < 1e-5 * (1 + want.norm("max"))
    with pytest.raises(TypeError):
        dl.TriskQ(T1, bound=dl.EdgeBound.LOCAL)  # no flux
    with pytest.raises(TypeError):
        dl.MassFluxRatio(h, mass, bound=dl.EdgeBoundOptions(dl.EdgeBound.POSITIVE, kappa=0.5))


@pytest.mark.parametrize("mapping", [dl.GridMapping.straight_on_primal(), dl.GridMapping.twisted_on_primal()])
def test_trisk_depth_cap(mapping):
    # The coefficients of TriskQ capped by the depth on a layer that is thin in places: antisymmetric, no effect on
    # an even layer, the derivatives of the active branch, and the node with the mass as an input.
    M = manifold(2, 12, mapping=mapping)
    T0, T1, T2 = (M.space(k, dl.Orientation.TWISTED) for k in range(3))
    S1, S2 = M.space(1, dl.Orientation.STRAIGHT), M.space(2, dl.Orientation.STRAIGHT)
    G, u = random_form(T1, 2), random_form(S1, 3)
    f = S2.from_function(lambda x, y: 2.0 + x + 0.3 * y)
    R = dl.TriskR(T2)
    even = T2.from_function(lambda x, y: 1 + 0.4 * np.sin(2 * np.pi * x))
    thin = T2.from_function(lambda x, y: 1e-3 + max(0.0, np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)))
    noise = random_form(T2, 1)  # no two depths or vorticities are the same: there the cap has a kink
    noise.vec.pointwiseMult(noise.vec, thin.vec)
    thin.axpy(0.3, noise)
    q, F = dl.trisk_potential_vorticity(f, thin, R), dl.MassFlux(S1)(thin, u)
    Q, free = dl.TriskQ(T1, depth_ratio=2, mass=thin), dl.TriskQ(T1)
    pairing = dl.TopologicalPairing(S1)
    size = Q(q, F).norm("max")
    assert abs(pairing(Q(q, F), G) + pairing(Q(q, G), F)) < 1e-11 * (1 + size)
    assert free(q, F).norm("max") > 2 * size
    qe = dl.trisk_potential_vorticity(f, even, R)
    Qe = dl.TriskQ(T1, depth_ratio=3, mass=even)
    assert (Qe(qe, F) - free(qe, F)).norm("max") < 1e-12
    assert (Q.linearization(q, F)(q) - Q(q, F)).norm("max") < 1e-11 * (1 + size)

    dh = random_form(T2, 4)
    dh.vec.pointwiseMult(dh.vec, thin.vec)
    want = Q.mass_derivative(q, F)(dh)
    values = []
    for sign in (1, -1):
        h = thin.copy()
        h.axpy(sign * 1e-5, dh)
        values.append(dl.TriskQ(T1, depth_ratio=2, mass=h)(q, F))
    fd = values[0] - values[1]
    fd.vec.scale(1 / 2e-5)
    assert (fd - want).norm("max") < 1e-4 * (1 + want.norm("max"))
    assert free.mass_derivative(q, F) is None

    args = [dl.Expr.argument(V, n) for V, n in ((T0, "q"), (T1, "F"), (S1, "u"), (T2, "h"))]
    N = dl.ComposedOperator(Q.node(*args), args)
    x, y = dl.MultiForm(N.domain_space), dl.MultiForm(N.range_space)
    for i, a in enumerate((q, F, u, thin)):
        x[i] = a
    N.apply(x, y)
    assert (y[0] - Q(q, F)).norm("max") < 1e-12 * (1 + size)
    with pytest.raises(TypeError):
        Q.node(*args[:3])  # no mass
    with pytest.raises(TypeError):
        dl.TriskQ(T1, depth_ratio=2)  # no mass
    with pytest.raises(TypeError):
        dl.TriskQ(T1, dl.QScheme.ACCURATE, depth_ratio=2, mass=thin)


def _swe_tendency(M, h, u, f, rec, closure=None):
    """The TRiSK shallow water tendencies (h_t, u_t, du_b/dt) with a depth reconstruction."""
    S0, S1 = M.space(0, dl.Orientation.STRAIGHT), M.space(1, dl.Orientation.STRAIGHT)
    T1, T2 = M.space(1, dl.Orientation.TWISTED), M.space(2, dl.Orientation.TWISTED)
    R, Q = dl.TriskR(T2), dl.TriskQ(T1)
    K, MF = dl.KineticEnergy(S1), dl.MassFlux(S1)
    meas = dl.trisk_cell_measures(T2)
    eta = dl.ExteriorDerivative(S1)(u)
    eta += f
    q = dl.trisk_potential_vorticity(eta, h, R)
    if M.mapping == dl.GridMapping.straight_on_primal() and closure is not None:
        q.set_boundary_values(dl.BoundaryRegion.all(), lambda x, y: 1.0)
    F = MF(h, u)
    kg = K(u)
    kg.axpy(1.0, h)
    B = S0.zeros()
    B.vec.pointwiseDivide(kg.vec, meas.vec)
    QF = Q(q, F)
    r = dl.MassFluxRatio(h, F, rec)
    ht = -dl.ExteriorDerivative(T1)(r(F))
    ubt = None
    if isinstance(closure, dl.TriskWallClosure):
        closure.set_wall_bernoulli(QF, B)
        ubt = closure.wall_circulation_tendency(B)
    ut = -(QF + r.pairing_adjoint()(dl.ExteriorDerivative(S0)(B)))
    return ht, ut, ubt, B, F


@pytest.mark.parametrize("mapping", MAPPINGS)
@pytest.mark.parametrize("boundary", [dl.Boundary.PERIODIC, dl.Boundary.GHOSTED])
def test_trisk_shallow_water_energy_and_ratio(mapping, boundary):
    topo = dl.StagTopology((8, 8), boundary=boundary, stencil_width=3)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo), mapping)
    S1, S2 = M.space(1, dl.Orientation.STRAIGHT), M.space(2, dl.Orientation.STRAIGHT)
    T1, T2 = M.space(1, dl.Orientation.TWISTED), M.space(2, dl.Orientation.TWISTED)
    walls = boundary == dl.Boundary.GHOSTED
    m1 = mapping == dl.GridMapping.twisted_on_primal()
    meas = dl.trisk_cell_measures(T2)
    h = random_form(T2, 1)
    h.vec.scale(0.2)
    h.vec.shift(1.0)
    h.vec.pointwiseMult(h.vec, meas.vec)
    u = random_form(S1, 2)
    closure = None
    if walls and m1:
        idx = T1.boundary_indices(dl.BoundaryRegion.all()).getIndices()
        u.vec.setValues(idx, np.zeros(len(idx)))
        u.vec.assemble()
        closure = dl.TriskWallClosure(S1)
        u.set_boundary_values(random_form(S1.boundary_space(), 3))
        with pytest.raises(TypeError):
            dl.TriskWallClosure(T1)
        with pytest.raises(TypeError):
            dl.TriskWallClosure(S1, dl.HodgeStar(S1, dl.HodgeOptions.galerkin()))
    elif walls:
        closure = True  # boundary q
    f = random_form(S2, 4)
    pairing = dl.TopologicalPairing(S1)
    for rec in dl.DepthReconstruction:
        ht, ut, ubt, B, F = _swe_tendency(M, h, u, f, rec, closure)
        dE = B.vec.dot(ht.vec) + pairing(ut, F)
        assert abs(dE) < 1e-11
        assert abs(ht.vec.sum()) < 1e-12
        r = dl.MassFluxRatio(h, F, rec)
        if rec == dl.DepthReconstruction.CENTERED:
            assert (r.ratio() - T1.zeros().fill(1.0)).norm("max") < 1e-14
        D = r.mass_derivative(F)
        assert D.domain.type == T2.type
        if ubt is not None:
            assert ubt.space.type == S1.boundary_space().type


def test_trisk_open_boundaries():
    """twisted_on_primal with an open face: mass, energy and PV compatibility with radiation data."""
    topo = dl.StagTopology((8, 8), boundary=dl.Boundary.GHOSTED)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo), dl.GridMapping.twisted_on_primal())
    S0, S1, S2 = (M.space(k, dl.Orientation.STRAIGHT) for k in range(3))
    T0, T1, T2 = (M.space(k, dl.Orientation.TWISTED) for k in range(3))
    right = dl.BoundaryRegion.face(0, dl.Side.HIGH)
    closure = dl.TriskWallClosure(S1, open=[right])
    assert len(closure.open) == 1
    R, Q, W = dl.TriskR(T2), dl.TriskQ(T1, open=[right]), dl.TriskW(T1, open=[right])
    K, MF = dl.KineticEnergy(S1), dl.MassFlux(S1)
    meas = dl.trisk_cell_measures(T2)
    h = random_form(T2, 1)
    h.vec.scale(0.2)
    h.vec.shift(1.0)
    h.vec.pointwiseMult(h.vec, meas.vec)
    u = random_form(S1, 2)
    for face in (dl.BoundaryRegion.face(0, dl.Side.LOW), dl.BoundaryRegion.face(1, dl.Side.LOW),
                 dl.BoundaryRegion.face(1, dl.Side.HIGH)):
        idx = T1.boundary_indices(face).getIndices()
        u.vec.setValues(idx, np.zeros(len(idx)))
    u.vec.assemble()
    u.set_boundary_values(random_form(S1.boundary_space(), 3))
    # f with q = 1 everywhere.
    d1 = dl.ExteriorDerivative(S1)
    f = R(h)
    f -= d1(u)
    eta = d1(u)
    eta += f
    q = dl.trisk_potential_vorticity(eta, h, R)
    one = T0.zeros().fill(1.0)
    assert (q - one).norm("max") < 1e-12
    F = MF(h, u)
    kg = K(u)
    kg.axpy(1.3, h)
    B = S0.zeros()
    B.vec.pointwiseDivide(kg.vec, meas.vec)
    QF = Q(q, F)
    assert (QF - W(F)).norm("max") < 1e-13
    closure.set_radiation_bernoulli(F, 1.3, 0.9, B)
    closure.set_wall_bernoulli(QF, B)
    ht = -dl.ExteriorDerivative(T1)(F)
    ut = -(QF + dl.ExteriorDerivative(S0)(B))
    ubt = closure.wall_circulation_tendency(B, q, F, one)
    # Radiation: d/dt (E - g H M) <= 0.
    dEa = B.vec.dot(ht.vec) + dl.TopologicalPairing(S1)(ut, F) - 1.3 * 0.9 * ht.vec.sum()
    assert dEa < -1e-6
    # PV compatibility on every dual cell (closed wall-crossing velocities held at zero).
    for face in (dl.BoundaryRegion.face(0, dl.Side.LOW), dl.BoundaryRegion.face(1, dl.Side.LOW),
                 dl.BoundaryRegion.face(1, dl.Side.HIGH)):
        idx = T1.boundary_indices(face).getIndices()
        ut.vec.setValues(idx, np.zeros(len(idx)))
    ut.vec.assemble()
    ut.set_boundary_values(ubt)
    assert (d1(ut) - R(ht)).norm("max") < 1e-11
    with pytest.raises(TypeError):
        closure.wall_circulation_tendency(B, q)
    with pytest.raises(TypeError):
        dl.TriskW(M.space(1, dl.Orientation.TWISTED), open=[dl.BoundaryRegion.face(2, dl.Side.LOW)])


def test_trisk_open_boundaries_straight_on_primal():
    """straight_on_primal with an open face: slot fluxes, radiation, mass, energy and PV compatibility."""
    topo = dl.StagTopology((8, 8), boundary=dl.Boundary.GHOSTED)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo), dl.GridMapping.straight_on_primal())
    S0, S1, S2 = (M.space(k, dl.Orientation.STRAIGHT) for k in range(3))
    T0, T1, T2 = (M.space(k, dl.Orientation.TWISTED) for k in range(3))
    right = dl.BoundaryRegion.face(0, dl.Side.HIGH)
    ob = dl.TriskOpenBoundary(T1, [right])
    assert len(ob.open) == 1 and ob.pv_space.type == T0.type
    R, W = dl.TriskR(T2), dl.TriskW(T1, open=[right])
    Q = dl.TriskQ(T1, wall_rule=dl.QWallRule.LOOP_MEAN, open=[right])
    K, MF = dl.KineticEnergy(S1), dl.MassFlux(S1)
    meas = dl.trisk_cell_measures(T2)
    h = random_form(T2, 1)
    h.vec.scale(0.2)
    h.vec.shift(1.0)
    h.vec.pointwiseMult(h.vec, meas.vec)
    u = random_form(S1, 2)
    d1 = dl.ExteriorDerivative(S1)
    f = R(h)
    f -= d1(u)
    eta = d1(u)
    eta += f
    q = dl.trisk_potential_vorticity(eta, h, R)
    q.set_boundary_values(dl.BoundaryRegion.all(), lambda x, y: 1.0)
    kg = K(u)
    kg.axpy(1.3, h)
    B = S0.zeros()
    B.vec.pointwiseDivide(kg.vec, meas.vec)
    F = MF(h, u)
    ob.set_radiation_flux(B, q, 1.3, 0.9, F)
    assert abs(ob.outward_flux(F)) > 1e-6
    # PV compatibility of W with the slot fluxes, and Q(1) = W.
    assert (d1(W(F)) - R(dl.ExteriorDerivative(T1)(F))).norm("max") < 1e-12
    QF = Q(q, F)
    assert (QF - W(F)).norm("max") < 1e-13
    ht = -dl.ExteriorDerivative(T1)(F)
    ut = -(QF + dl.ExteriorDerivative(S0)(B))
    assert abs(ht.vec.sum() + ob.outward_flux(F)) < 1e-12
    dE = B.vec.dot(ht.vec) + dl.TopologicalPairing(S1)(ut, F)
    assert abs(dE + ob.energy_flux(B, q, F)) < 1e-11
    assert dE - 1.3 * 0.9 * ht.vec.sum() < -1e-6
    assert abs(d1(ut).vec.sum() + ob.pv_flux(q, F)) < 1e-11
    assert (d1(ut) - R(ht)).norm("max") < 1e-11
    q_in = T0.zeros()
    q_in.set_boundary_values(dl.BoundaryRegion.all(), lambda x, y: 2.0)
    ob.set_open_pv(F, q_in, q)
    with pytest.raises(TypeError):
        ob.set_radiation_flux(B, q, -1.0, 1.0, F)
    with pytest.raises(TypeError):
        dl.TriskOpenBoundary(M.space(1, dl.Orientation.STRAIGHT), [right])


def _measures(V):
    """The measures of the n-cells of an n-form space (diagonal star of the constant 0-form 1)."""
    P = dl.HodgeStar(V).range
    one = P.zeros()
    one.vec.set(1.0)
    return dl.HodgeStar(P)(one)


def test_interior_product_adjoint_and_fixed_arguments():
    M = manifold(2, 6)
    X = random_form(M.space(1, dl.Orientation.TWISTED), 3)
    V = M.space(1, dl.Orientation.STRAIGHT)
    ip = dl.InteriorProduct(X.space, V, dl.ExtrusionScheme())
    a = random_form(V, 4)
    b = random_form(ip.range.dual_space(), 5)
    ia = ip(X, a)
    lhs = dl.TopologicalPairing(ip.range)(ia, b)
    rhs = dl.TopologicalPairing(V)(a, ip.adjoint()(X, b))
    assert abs(lhs - rhs) < 1e-12 * (1 + abs(lhs))
    # fix_left keeps X alive and follows its changes.
    A = ip.fix_left(X.copy())
    diff = A(a)
    diff -= ia
    assert diff.norm("max") < 1e-12
    y = ip.range.zeros()
    ip.fix_left(X).assemble().mult(a.vec, y.vec)
    y -= ia
    assert y.norm("max") < 1e-12


def test_weno_interior_product():
    topo = dl.StagTopology((32,), boundary=dl.Boundary.PERIODIC, stencil_width=3)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    X = M.space(0, dl.Orientation.TWISTED).from_function(lambda x: 1.0)
    V1 = M.space(1, dl.Orientation.STRAIGHT)
    a = V1.from_function(lambda x: math.cos(2 * math.pi * x), order=8)
    ip = dl.InteriorProduct(X.space, V1, dl.ExtrusionScheme(dl.Reconstruction.WENO5))
    c = ip(X, a)
    L = ip.linearization(X, a)
    d = L(a)
    d -= c
    assert d.norm("max") < 1e-12
    with pytest.raises(TypeError):
        ip.fix_left(X)


@pytest.mark.parametrize("order", [3, 5])
def test_weno_family(order):
    # The WENO family with Jiang-Shu weights equals the WENO3/WENO5 presets to round-off.
    recon = dl.ReconstructionOptions(order, dl.WenoWeights.JIANG_SHU)
    s = dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=recon)
    assert s.name == f"extrusion-weno{order}-jiang-shu" and s.stencil_width == (order + 1) // 2
    preset = dl.ExtrusionScheme(dl.Reconstruction.WENO3 if order == 3 else dl.Reconstruction.WENO5)
    for boundary in (dl.Boundary.PERIODIC, dl.Boundary.GHOSTED):
        topo = dl.StagTopology((24, 20), boundary=boundary, stencil_width=3)
        M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
        X = M.space(1, dl.Orientation.TWISTED).from_vector_field(lambda x, y: [1.0 - y, 0.5 + x],
                                                                 dl.FieldKind.N_MINUS_ONE_FORM)
        V = M.space(2, dl.Orientation.TWISTED)
        a = V.from_function(lambda x, y: 1.0 if (x - 0.4) ** 2 + (y - 0.5) ** 2 < 0.06 else 0.1, order=4)
        c = dl.InteriorProduct(X.space, V, s)(X, a)
        c -= dl.InteriorProduct(X.space, V, preset)(X, a)
        assert c.norm("max") < 1e-12
    with pytest.raises(ValueError):
        dl.ReconstructionOptions(9)
    # On blocks the family has the Jiang-Shu and Z rules (orders 3 and 5) only.
    with pytest.raises(TypeError):
        dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=dl.ReconstructionOptions(5, dl.WenoWeights.Z_PLUS),
                           stencil=dl.ExtrusionStencil.BLOCK)


def test_automatic_epsilon():
    # EpsilonScale.AUTO (the default) mirrors declib::resolved_epsilon_scale: the fixed epsilon for Z of
    # order 5 and 7, WENO-CU6, TENO and the adaptive-order family (also on directional and sector
    # candidates), the domain mean for Jiang-Shu, Z+, order 3, blocks and the presets.
    R, W, E, S = dl.Reconstruction, dl.WenoWeights, dl.EpsilonScale, dl.ExtrusionStencil
    o = dl.ReconstructionOptions()
    assert o.weights == W.Z and o.epsilon_scale == E.AUTO
    assert o.resolved_epsilon_scale(R.WENO) == E.FIXED
    assert dl.ReconstructionOptions(7).resolved_epsilon_scale(R.WENO) == E.FIXED
    assert dl.ReconstructionOptions(6, W.CENTRAL_UPWIND).resolved_epsilon_scale(R.WENO) == E.FIXED
    assert dl.ReconstructionOptions(5, W.JIANG_SHU).resolved_epsilon_scale(R.WENO) == E.DOMAIN_MEAN
    assert dl.ReconstructionOptions(5, W.Z_PLUS).resolved_epsilon_scale(R.WENO) == E.DOMAIN_MEAN
    assert dl.ReconstructionOptions(3).resolved_epsilon_scale(R.WENO) == E.DOMAIN_MEAN
    assert o.resolved_epsilon_scale(R.TENO) == E.FIXED
    assert o.resolved_epsilon_scale(R.ADAPTIVE_ORDER) == E.FIXED
    assert o.resolved_epsilon_scale(R.WENO, S.BLOCK) == E.DOMAIN_MEAN
    assert o.resolved_epsilon_scale(R.WENO, S.DIRECTIONAL) == E.FIXED
    assert o.resolved_epsilon_scale(R.TENO, S.SECTOR) == E.FIXED
    assert o.resolved_epsilon_scale(R.WENO5) == E.DOMAIN_MEAN
    assert dl.ReconstructionOptions(5, epsilon_scale=E.DOMAIN_MEAN).resolved_epsilon_scale(R.TENO) == E.DOMAIN_MEAN
    # Names show the epsilon where it differs from the automatic one (as the C++ names).
    for recon, name in ((dl.ReconstructionOptions(), "extrusion-weno5-z"),
                        (dl.ReconstructionOptions(epsilon_scale=E.DOMAIN_MEAN), "extrusion-weno5-z-dm"),
                        (dl.ReconstructionOptions(fixed_epsilon=1e-30), "extrusion-weno5-z-eps1e-30"),
                        (dl.ReconstructionOptions(5, W.JIANG_SHU, epsilon_scale=E.FIXED),
                         "extrusion-weno5-jiang-shu-eps1e-40"),
                        (dl.ReconstructionOptions(5, W.JIANG_SHU), "extrusion-weno5-jiang-shu")):
        s = dl.ExtrusionScheme(R.WENO, recon=recon)
        assert s.name == name
    assert dl.ExtrusionScheme(R.WENO, recon=dl.ReconstructionOptions()).is_differentiable_in_form
    assert not dl.ExtrusionScheme(R.WENO, recon=dl.ReconstructionOptions(
        epsilon_scale=E.DOMAIN_MEAN)).is_differentiable_in_form


@pytest.mark.parametrize("weights", ["Z", "Z_PLUS"])
def test_weno_weight_rules(weights):
    # The weight rules reproduce linear data with inflow values from the same function, keep the
    # scale invariance of the domain-mean epsilon, and carry their parameters into the name (Z
    # takes the fixed epsilon by default, so its domain mean is named).
    w = getattr(dl.WenoWeights, weights)
    s = dl.ExtrusionScheme(dl.Reconstruction.WENO,
                           recon=dl.ReconstructionOptions(5, w, epsilon_scale=dl.EpsilonScale.DOMAIN_MEAN))
    assert s.name == "extrusion-weno5-" + w.value.replace("_", "-") + ("-dm" if w == dl.WenoWeights.Z else "")
    topo = dl.StagTopology((24,), boundary=dl.Boundary.GHOSTED, stencil_width=4)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    XS = M.space(0, dl.Orientation.TWISTED)
    X = XS.from_function(lambda x: 0.7)
    X.set_exterior_values(lambda x: 0.7)
    V = M.space(1, dl.Orientation.STRAIGHT)
    a = V.from_function(lambda x: 0.3 + 2.0 * x - x * x, order=6)
    a.set_exterior_values(lambda x: 0.3 + 2.0 * x - x * x, order=6)
    ip = dl.InteriorProduct(XS, V, s)
    got = ip(X, a)
    want = ip.range.from_function(lambda x: 0.7 * (0.3 + 2.0 * x - x * x))
    got -= want
    assert got.norm("max") < 1e-11
    b = V.from_function(lambda x: 1.0 if x < 0.5 else 0.2, order=6)
    y = ip(X, b)
    b *= 1e-6
    y2 = ip(X, b)
    y2 *= 1e6
    y2 -= y
    assert y2.norm("max") < 1e-10 * y.norm("max")
    fixed = dl.ReconstructionOptions(3, w, epsilon_scale=dl.EpsilonScale.FIXED, fixed_epsilon=1e-6)
    assert dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=fixed).name == (
        "extrusion-weno3-" + w.value.replace("_", "-") + "-eps1e-06")
    with pytest.raises(ValueError):
        dl.ReconstructionOptions(5, w, z_power=3.0) if w != dl.WenoWeights.Z else dl.ReconstructionOptions(
            5, w, z_power=0.0)


@pytest.mark.parametrize("variant", ["teno5", "teno6_smooth", "teno8_adaptive", "cu6"])
def test_teno_and_cu6(variant):
    # TENO and WENO-CU6 reproduce quadratics with inflow values from the same function (falling
    # back to the WENO family near the walls), keep the scale invariance of the domain-mean
    # epsilon, carry their options into the name and the stencil width, and check them. (Their
    # default is the fixed epsilon, so the domain mean is named.)
    dm = dl.EpsilonScale.DOMAIN_MEAN
    if variant == "cu6":
        s = dl.ExtrusionScheme(dl.Reconstruction.WENO,
                               recon=dl.ReconstructionOptions(6, dl.WenoWeights.CENTRAL_UPWIND, epsilon_scale=dm))
        name, width = "extrusion-weno6-central-upwind-dm", 3
    else:
        order = int(variant[4])
        r = dl.ReconstructionOptions(order, teno_cutoff_kind=dl.TenoCutoff.SMOOTH if "smooth" in variant
                                     else dl.TenoCutoff.SHARP, adaptive_cutoff="adaptive" in variant,
                                     epsilon_scale=dm)
        s = dl.ExtrusionScheme(dl.Reconstruction.TENO, recon=r)
        name = f"extrusion-teno{order}" + ("-smooth" if "smooth" in variant else "") + (
            "-adaptive" if "adaptive" in variant else "") + "-dm"
        width = 4 if order == 8 else 3
    assert s.name == name
    assert s.stencil_width == width
    topo = dl.StagTopology((24,), boundary=dl.Boundary.GHOSTED, stencil_width=4)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    XS = M.space(0, dl.Orientation.TWISTED)
    X = XS.from_function(lambda x: 0.7)
    X.set_exterior_values(lambda x: 0.7)
    V = M.space(1, dl.Orientation.STRAIGHT)
    a = V.from_function(lambda x: 0.3 + 2.0 * x - x * x, order=6)
    a.set_exterior_values(lambda x: 0.3 + 2.0 * x - x * x, order=6)
    ip = dl.InteriorProduct(XS, V, s)
    got = ip(X, a)
    want = ip.range.from_function(lambda x: 0.7 * (0.3 + 2.0 * x - x * x))
    got -= want
    assert got.norm("max") < 1e-10
    b = V.from_function(lambda x: 1.0 if x < 0.5 else 0.2, order=6)
    y = ip(X, b)
    b *= 1e-6
    y2 = ip(X, b)
    y2 *= 1e6
    y2 -= y
    assert y2.norm("max") < 1e-9 * y.norm("max")
    with pytest.raises(ValueError):
        dl.ExtrusionScheme(dl.Reconstruction.TENO, recon=dl.ReconstructionOptions(3))
    with pytest.raises(ValueError):
        dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=dl.ReconstructionOptions(6))
    with pytest.raises(ValueError):
        dl.ReconstructionOptions(5, teno_cutoff=1e-6, adaptive_cutoff=True)
    with pytest.raises(ValueError):
        dl.ReconstructionOptions(5, teno_steepness=2.0)
    with pytest.raises(ValueError):
        dl.ExtrusionScheme(dl.Reconstruction.WENO,
                           recon=dl.ReconstructionOptions(5, teno_cutoff_kind=dl.TenoCutoff.SMOOTH))
    r = dl.ReconstructionOptions(8, teno_cutoff=1e-6, gamma_power=4.0, epsilon_scale=dl.EpsilonScale.FIXED)
    assert dl.ExtrusionScheme(dl.Reconstruction.TENO, recon=r).name == "extrusion-teno8-ct1e-06-q4"
    r = dl.ReconstructionOptions(8, fixed_epsilon=1e-30)
    assert dl.ExtrusionScheme(dl.Reconstruction.TENO, recon=r).name == "extrusion-teno8-eps1e-30"
    # TENO7 was removed (FINDINGS.md section 9.2), and TENO has its own weights.
    with pytest.raises(ValueError):
        dl.ExtrusionScheme(dl.Reconstruction.TENO, recon=dl.ReconstructionOptions(7))
    with pytest.raises(ValueError):
        dl.ExtrusionScheme(dl.Reconstruction.TENO, recon=dl.ReconstructionOptions(5, dl.WenoWeights.Z_PLUS))


@pytest.mark.parametrize("variant", ["weno_ao", "cweno_z", "weno7_z"])
def test_adaptive_order(variant):
    # The adaptive-order family (WENO-AO, CWENO-Z) and WENO7 reproduce the polynomials of their
    # candidates with inflow values from the same function (falling back to the WENO family near
    # the walls), carry their options into the name and the stencil width, and check them.
    if variant == "weno7_z":
        family = dl.Reconstruction.WENO
        r = dl.ReconstructionOptions(7, dl.WenoWeights.Z)
        name, width, degree = "extrusion-weno7-z", 4, 3
    else:
        family = dl.Reconstruction.ADAPTIVE_ORDER
        scheme = dl.AdaptiveOrderScheme(variant)
        r = dl.ReconstructionOptions(5, adaptive=scheme)
        name = {"weno_ao": "extrusion-weno-ao5", "cweno_z": "extrusion-cweno-z5"}[variant]
        width, degree = 3, 2
    s = dl.ExtrusionScheme(family, recon=r)
    assert s.name == name
    assert s.stencil_width == width
    f = [lambda x: 0.3, lambda x: 0.3 + 2.0 * x, lambda x: 0.3 + 2.0 * x - x * x,
         lambda x: 0.3 + 2.0 * x - x * x + 0.5 * x ** 3][degree]
    topo = dl.StagTopology((24,), boundary=dl.Boundary.GHOSTED, stencil_width=4)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    XS = M.space(0, dl.Orientation.TWISTED)
    X = XS.from_function(lambda x: 0.7)
    X.set_exterior_values(lambda x: 0.7)
    V = M.space(1, dl.Orientation.STRAIGHT)
    a = V.from_function(f, order=6)
    a.set_exterior_values(f, order=6)
    ip = dl.InteriorProduct(XS, V, s)
    got = ip(X, a)
    want = ip.range.from_function(lambda x: 0.7 * f(x), order=6)
    got -= want
    assert got.norm("max") < 1e-10
    if family == dl.Reconstruction.ADAPTIVE_ORDER:
        with pytest.raises(ValueError):
            dl.ExtrusionScheme(family, recon=dl.ReconstructionOptions(7, adaptive=scheme))
        with pytest.raises(ValueError):
            dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=dl.ReconstructionOptions(5, adaptive=scheme)
                               if scheme != dl.AdaptiveOrderScheme.WENO_AO
                               else dl.ReconstructionOptions(5, linear_weight_high=0.9))
    with pytest.raises(ValueError):
        dl.ReconstructionOptions(5, linear_weight_high=1.0)
    hi = dl.ReconstructionOptions(5, adaptive=dl.AdaptiveOrderScheme.WENO_AO, linear_weight_high=0.9,
                                  linear_weight_low=0.8)
    assert dl.ExtrusionScheme(dl.Reconstruction.ADAPTIVE_ORDER, recon=hi).name == "extrusion-weno-ao5-hi0.9-lo0.8"
    with pytest.raises(ValueError):  # own weights: only the default (or Jiang-Shu)
        dl.ExtrusionScheme(dl.Reconstruction.ADAPTIVE_ORDER,
                           recon=dl.ReconstructionOptions(5, dl.WenoWeights.Z_PLUS))


@pytest.mark.parametrize("variant", ["mc", "koren", "superbee", "mp5", "ppm", "weno5_mp"])
def test_limited_reconstructions(variant):
    # The TVD limiters, MP5, PPM and the MP clip after a family reproduce lines with inflow values
    # from the same line (one-sided slopes and the WENO5 fallback next to the walls), carry their
    # options into the name and the stencil width, and check them.
    if variant == "mp5":
        s, name, width = dl.ExtrusionScheme(dl.Reconstruction.MP5), "extrusion-mp5", 3
    elif variant == "ppm":
        s, name, width = dl.ExtrusionScheme(dl.Reconstruction.PPM), "extrusion-ppm", 3
    elif variant == "weno5_mp":
        s = dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=dl.ReconstructionOptions(
            5, dl.WenoWeights.Z, monotonicity_preserving=True))
        name, width = "extrusion-weno5-z-mp", 3
    else:
        s = dl.ExtrusionScheme(dl.Reconstruction.LIMITED,
                               recon=dl.ReconstructionOptions(limiter=dl.SlopeLimiter(variant)))
        name, width = "extrusion-limited-" + variant.replace("_", "-"), 2
    assert s.name == name
    assert s.stencil_width == width
    f = lambda x: 0.3 + 2.0 * x
    topo = dl.StagTopology((24,), boundary=dl.Boundary.GHOSTED, stencil_width=4)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    XS = M.space(0, dl.Orientation.TWISTED)
    X = XS.from_function(lambda x: 0.7)
    X.set_exterior_values(lambda x: 0.7)
    V = M.space(1, dl.Orientation.STRAIGHT)
    a = V.from_function(f, order=6)
    a.set_exterior_values(f, order=6)
    ip = dl.InteriorProduct(XS, V, s)
    got = ip(X, a)
    want = ip.range.from_function(lambda x: 0.7 * f(x), order=6)
    got -= want
    assert got.norm("max") < 1e-10
    with pytest.raises(ValueError):
        dl.ExtrusionScheme(dl.Reconstruction.WENO5, recon=dl.ReconstructionOptions(monotonicity_preserving=True))
    with pytest.raises(ValueError):
        dl.ExtrusionScheme(dl.Reconstruction.PPM, recon=dl.ReconstructionOptions(mp_alpha=2.0))
    with pytest.raises(ValueError):
        dl.ExtrusionScheme(dl.Reconstruction.WENO5, recon=dl.ReconstructionOptions(limiter=dl.SlopeLimiter.SUPERBEE))
    with pytest.raises(ValueError):
        dl.ReconstructionOptions(mp_alpha=0.0)
    with pytest.raises(TypeError):
        dl.ExtrusionScheme(dl.Reconstruction.MP5, stencil=dl.ExtrusionStencil.BLOCK)
    assert dl.ExtrusionScheme(dl.Reconstruction.MP5, recon=dl.ReconstructionOptions(mp_alpha=2.0)).name == \
        "extrusion-mp5-alpha2"


@pytest.mark.parametrize("variant", ["weno5_z", "teno6", "mc", "mp5", "ppm"])
def test_bvd(variant):
    # THINC-BVD after a family or a limited reconstruction: the name and the stencil width (4), lines
    # with inflow values from the same line stay exact (the rule stands next to walls and THINC is
    # never picked where the rule is exact), the frozen linearization reproduces apply on a step
    # (where THINC is picked), and the options are checked.
    opts = dict(bvd=True, thinc_beta=2.0)
    if variant == "weno5_z":
        s = dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=dl.ReconstructionOptions(5, dl.WenoWeights.Z, **opts))
        name = "extrusion-weno5-z-bvd-beta2"
    elif variant == "teno6":
        s = dl.ExtrusionScheme(dl.Reconstruction.TENO, recon=dl.ReconstructionOptions(6, **opts))
        name = "extrusion-teno6-bvd-beta2"
    elif variant == "mc":
        s = dl.ExtrusionScheme(dl.Reconstruction.LIMITED, recon=dl.ReconstructionOptions(**opts))
        name = "extrusion-limited-mc-bvd-beta2"
    elif variant == "mp5":
        s = dl.ExtrusionScheme(dl.Reconstruction.MP5, recon=dl.ReconstructionOptions(mp_alpha=2.0, **opts))
        name = "extrusion-mp5-alpha2-bvd-beta2"
    else:
        s = dl.ExtrusionScheme(dl.Reconstruction.PPM, recon=dl.ReconstructionOptions(**opts))
        name = "extrusion-ppm-bvd-beta2"
    assert s.name == name
    assert s.stencil_width == 4
    f = lambda x: 0.3 + 2.0 * x
    topo = dl.StagTopology((24,), boundary=dl.Boundary.GHOSTED, stencil_width=4)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    XS = M.space(0, dl.Orientation.TWISTED)
    X = XS.from_function(lambda x: 0.7)
    X.set_exterior_values(lambda x: 0.7)
    V = M.space(1, dl.Orientation.STRAIGHT)
    a = V.from_function(f, order=6)
    a.set_exterior_values(f, order=6)
    ip = dl.InteriorProduct(XS, V, s)
    got = ip(X, a)
    want = ip.range.from_function(lambda x: 0.7 * f(x), order=6)
    got -= want
    assert got.norm("max") < 1e-10
    topo = dl.StagTopology((32,), boundary=dl.Boundary.PERIODIC, stencil_width=4)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    XS = M.space(0, dl.Orientation.TWISTED)
    X = XS.from_function(lambda x: 0.7)
    V = M.space(1, dl.Orientation.TWISTED)
    a = V.from_function(lambda x: 1.0 if 0.3 < x < 0.62 else 0.1, order=6)
    ip = dl.InteriorProduct(XS, V, s)
    c = ip(X, a)
    d = ip.linearization(X, a)(a)
    d -= c
    assert d.norm("max") < 1e-12
    with pytest.raises(ValueError):
        dl.ReconstructionOptions(thinc_beta=0.0, bvd=True)
    with pytest.raises(ValueError):
        dl.ReconstructionOptions(thinc_beta=2.0)
    with pytest.raises(ValueError):
        dl.ExtrusionScheme(dl.Reconstruction.WENO5, recon=dl.ReconstructionOptions(bvd=True))
    with pytest.raises(ValueError):
        dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=dl.ReconstructionOptions(7, dl.WenoWeights.Z, bvd=True))
    # Order 5 and up on the domain-mean epsilon blows up with BVD unless the MP clip runs first;
    # order 3 (which takes the domain mean) is fine.
    with pytest.raises(ValueError):
        dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=dl.ReconstructionOptions(5, dl.WenoWeights.JIANG_SHU,
                                                                                  bvd=True))
    with pytest.raises(ValueError):
        dl.ExtrusionScheme(dl.Reconstruction.TENO, recon=dl.ReconstructionOptions(
            5, epsilon_scale=dl.EpsilonScale.DOMAIN_MEAN, bvd=True))
    assert dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=dl.ReconstructionOptions(
        5, dl.WenoWeights.JIANG_SHU, bvd=True, monotonicity_preserving=True)).name == \
        "extrusion-weno5-jiang-shu-mp-bvd"
    assert dl.ExtrusionScheme(dl.Reconstruction.WENO, recon=dl.ReconstructionOptions(3, bvd=True)).name == \
        "extrusion-weno3-z-bvd"
    with pytest.raises(TypeError):
        dl.ExtrusionScheme(dl.Reconstruction.MP5, stencil=dl.ExtrusionStencil.BLOCK,
                           recon=dl.ReconstructionOptions(bvd=True))


@pytest.mark.parametrize("stencil", ["BLOCK", "DIRECTIONAL", "SECTOR"])
def test_block_stencils(stencil):
    # Multi-dimensional blocks with multi-resolution WENO, or with the directional candidates of
    # Dumbser and Kaeser, or with the sector candidates: same order as the pencils on smooth data, the frozen linearization
    # reproduces apply, and the limiters build.
    st = getattr(dl.ExtrusionStencil, stencil)
    s = dl.ExtrusionScheme(dl.Reconstruction.WENO5, stencil=st)
    width = 3 if stencil == "BLOCK" else 5
    assert s.name == "extrusion-weno5-" + stencil.lower() and s.stencil_width == width
    errors = []
    for N in (16, 32):
        topo = dl.StagTopology((N, N), boundary=dl.Boundary.PERIODIC, stencil_width=width)
        M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
        X = M.space(1, dl.Orientation.TWISTED).from_vector_field(lambda x, y: [1.0, 0.5],
                                                                 dl.FieldKind.N_MINUS_ONE_FORM)
        V = M.space(2, dl.Orientation.STRAIGHT)
        a = V.from_function(lambda x, y: math.sin(2 * math.pi * x) * math.cos(2 * math.pi * y), order=8)
        ip = dl.InteriorProduct(X.space, V, s)
        c = ip(X, a)
        d = ip.linearization(X, a)(a)
        d -= c
        assert d.norm("max") < 1e-11
        # i_X (f dx^dy) = f (u dy - v dx): the de Rham map of the exact 1-form.
        want = ip.range.from_function(
            lambda x, y: [-0.5 * math.sin(2 * math.pi * x) * math.cos(2 * math.pi * y),
                          1.0 * math.sin(2 * math.pi * x) * math.cos(2 * math.pi * y)], order=8,
            kind=dl.FieldKind.ONE_FORM)
        c -= want
        errors.append(c.norm("max") / want.norm("max"))
    assert math.log2(errors[0] / errors[1]) > 4.5
    # Face bounds, mixing ratios and smooth switches act on blocks as on pencils.
    b = dl.ExtrusionScheme(dl.Reconstruction.WENO5, bound=dl.FaceBound.POSITIVE, stencil=st)
    assert b.name == "extrusion-weno5-positive-" + stencil.lower()
    t = dl.ExtrusionScheme(dl.Reconstruction.WENO5, upwind_switch=dl.UpwindSwitch.TANH, switch_width=0.1, stencil=st)
    assert t.name == "extrusion-weno5-tanh-" + stencil.lower()
    V2 = M.space(2, dl.Orientation.TWISTED)
    rho = V2.from_function(lambda x, y: 1.0 + 0.5 * math.sin(2 * math.pi * x), order=4)
    s2 = rho.copy()
    s2 *= 3.0
    Xf = M.space(1, dl.Orientation.TWISTED).from_vector_field(lambda x, y: [1.0, 0.5],
                                                             kind=dl.FieldKind.N_MINUS_ONE_FORM)
    lr, ls = V2.zeros(), V2.zeros()
    dl.LieDerivative(Xf, V2, b).apply(rho, lr)
    dl.LieDerivative(Xf, V2, b, carrier=rho, lower=0.0, upper=10.0).apply(s2, ls)
    ls.axpy(-3.0, lr)
    assert ls.norm("max") < 1e-12 * lr.norm("max")



@pytest.mark.parametrize("stencil", ["BLOCK", "DIRECTIONAL", "SECTOR"])
def test_block_weight_rules(stencil):
    # Z weights and the TENO cutoff on block stencils: with the fixed epsilon of the papers the
    # product is homogeneous of degree 1 in the form, and the frozen linearization reproduces apply.
    st = getattr(dl.ExtrusionStencil, stencil)
    z = dl.ExtrusionScheme(dl.Reconstruction.WENO, stencil=st,
                           recon=dl.ReconstructionOptions(5, dl.WenoWeights.Z, epsilon_scale=dl.EpsilonScale.FIXED))
    t = dl.ExtrusionScheme(dl.Reconstruction.TENO, stencil=st,
                           recon=dl.ReconstructionOptions(5, epsilon_scale=dl.EpsilonScale.FIXED))
    # The fixed epsilon is the automatic one on directional and sector candidates, not on blocks.
    eps = "eps1e-40-" if stencil == "BLOCK" else ""
    assert z.name == "extrusion-weno5-z-" + eps + stencil.lower()
    assert t.name == "extrusion-teno5-" + eps + stencil.lower()
    topo = dl.StagTopology((16, 16), boundary=dl.Boundary.PERIODIC, stencil_width=5)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    X = M.space(1, dl.Orientation.TWISTED).from_vector_field(lambda x, y: [1.0 - y, 0.5 + x],
                                                             dl.FieldKind.N_MINUS_ONE_FORM)
    V = M.space(2, dl.Orientation.TWISTED)
    a = V.from_function(lambda x, y: 1.0 if (x - 0.4) ** 2 + (y - 0.5) ** 2 < 0.06 else 0.0, order=4)
    for s in (z, t):
        ip = dl.InteriorProduct(X.space, V, s)
        c = ip(X, a)
        b = a.copy()
        b *= 1e4
        d = ip(X, b)
        d.axpy(-1e4, c)
        assert d.norm("max") < 1e-12 * 1e4 * c.norm("max")
        e = ip.linearization(X, a)(a)
        e -= c
        assert e.norm("max") < 1e-11
    for order in (6, 8):
        with pytest.raises(TypeError):
            dl.ExtrusionScheme(dl.Reconstruction.TENO, recon=dl.ReconstructionOptions(order), stencil=st)


@pytest.mark.parametrize("limiter", ["BARTH_JESPERSEN"])
def test_limited_blocks(limiter):
    # The limited linear reconstruction on blocks: second order on smooth data, face values of a square in
    # the upwind range, the frozen linearization reproduces apply. (The Venkatakrishnan and MLP block
    # limiters were removed: FINDINGS.md section 9.2.)
    lim = getattr(dl.BlockLimiter, limiter)
    s = dl.ExtrusionScheme(dl.Reconstruction.LIMITED, stencil=dl.ExtrusionStencil.BLOCK,
                           recon=dl.ReconstructionOptions(block_limiter=lim))
    assert s.name == "extrusion-limited-" + lim.value.replace("_", "-") + "-block" and s.stencil_width == 2
    errors = []
    for N in (32, 64):
        topo = dl.StagTopology((N, N), boundary=dl.Boundary.PERIODIC, stencil_width=2)
        M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
        X = M.space(1, dl.Orientation.TWISTED).from_vector_field(lambda x, y: [1.0, 0.5],
                                                                 dl.FieldKind.N_MINUS_ONE_FORM)
        V = M.space(2, dl.Orientation.STRAIGHT)
        a = V.from_function(lambda x, y: math.sin(2 * math.pi * x) * math.cos(2 * math.pi * y), order=8)
        ip = dl.InteriorProduct(X.space, V, s)
        c = ip(X, a)
        d = ip.linearization(X, a)(a)
        d -= c
        assert d.norm("max") < 1e-11
        want = ip.range.from_function(
            lambda x, y: [-0.5 * math.sin(2 * math.pi * x) * math.cos(2 * math.pi * y),
                          1.0 * math.sin(2 * math.pi * x) * math.cos(2 * math.pi * y)], order=8,
            kind=dl.FieldKind.ONE_FORM)
        c -= want
        errors.append(c.norm("2") / want.norm("2"))
    assert math.log2(errors[0] / errors[1]) > 1.8
    sq = V.from_function(lambda x, y: 1.0 if 0.3 < x < 0.7 and 0.25 < y < 0.65 else 0.0, order=2)
    f = ip(X, sq)
    up = dl.InteriorProduct(X.space, V, dl.ExtrusionScheme(dl.Reconstruction.UPWIND))(X, sq)
    assert f.norm("max") <= up.norm("max") * (1 + 1e-12)
    with pytest.raises(TypeError):
        dl.ExtrusionScheme(dl.Reconstruction.LIMITED, stencil=dl.ExtrusionStencil.DIRECTIONAL)

def test_vector_field_representations():
    topo = dl.StagTopology((8, 8), boundary=dl.Boundary.PERIODIC, stencil_width=4)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    V = M.space(2, dl.Orientation.STRAIGHT)
    a = random_form(V, 8)
    s = dl.ExtrusionScheme(velocity_order=6)
    assert s.name == "extrusion-centered-u6" and s.stencil_width == 4
    # A constant field as a vector 0-form and as a flux gives the same product.
    u = lambda x, y: [0.3, -0.2]  # noqa: E731
    U = M.space(0, dl.Orientation.STRAIGHT, dl.Bundle.tangent(2)).from_vector_field(u)
    F = M.space(1, dl.Orientation.TWISTED).from_vector_field(u, dl.FieldKind.N_MINUS_ONE_FORM)
    ip = dl.InteriorProduct(F.space, V, s)
    assert ip.representation == dl.VectorRepresentation.FLUX
    assert dl.InteriorProduct(U.space, V, s).representation == dl.VectorRepresentation.VECTOR
    r = dl.InteriorProduct(U.space, V, s)(U, a)
    r -= ip(F, a)
    assert r.norm("max") < 1e-12
    L = dl.lie_derivative(F, V, s)(a)
    L -= dl.ExteriorDerivative(ip.range)(ip(F, a))
    assert L.norm("max") < 1e-12
    # Straight 1-forms and twisted vector 0-forms do not advect.
    with pytest.raises(TypeError):
        dl.InteriorProduct(M.space(1, dl.Orientation.STRAIGHT), V, s)
    with pytest.raises(TypeError):
        dl.InteriorProduct(M.space(0, dl.Orientation.TWISTED, dl.Bundle.tangent(2)), V, s)
    with pytest.raises(ValueError):
        dl.ExtrusionScheme(velocity_order=3)


@pytest.mark.parametrize("mapping", MAPPINGS)
def test_one_forms_and_n_minus_one_forms_in_2d(mapping):
    N = 5
    h = 1.0 / N
    M = manifold(2, N, mapping=mapping)
    u = lambda x, y: [0.0, 1.0]  # noqa: E731
    for o in (dl.Orientation.STRAIGHT, dl.Orientation.TWISTED):
        V = M.space(1, o)
        # 2D 1-forms must say how a vector field is read.
        with pytest.raises(TypeError):
            V.from_function(u)
        with pytest.raises(TypeError):
            V.from_vector_field(u)
        # Tangent: u . t on y-edges. Normal: nu is t turned clockwise, so
        # an x-edge holds -u_y h.
        t = V.from_vector_field(u, dl.FieldKind.ONE_FORM).vec
        f = V.from_vector_field(u, dl.FieldKind.N_MINUS_ONE_FORM).vec
        assert abs(t.max()[1] - h) < 1e-14 and abs(t.min()[1]) < 1e-14
        assert abs(f.min()[1] + h) < 1e-14 and abs(f.max()[1]) < 1e-14
        # from_function with a kind reads the same field the same way.
        g = V.from_function(u, kind=dl.FieldKind.N_MINUS_ONE_FORM)
        g -= V.from_vector_field(u, dl.FieldKind.N_MINUS_ONE_FORM)
        assert g.norm("max") < 1e-14


def test_lie_derivative_commutes_with_d():
    M = manifold(2, 5, boundary=dl.Boundary.GHOSTED)
    X = random_form(M.space(1, dl.Orientation.TWISTED), 6)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    d = dl.ExteriorDerivative(V0)
    s = dl.ExtrusionScheme()
    q = random_form(V0, 7)
    lhs = d(dl.lie_derivative(X, V0, s)(q))
    rhs = dl.lie_derivative(X, d.range, s)(d(q))
    lhs -= rhs
    assert lhs.norm("max") < 1e-11


@pytest.mark.parametrize("recon", ["UPWIND", "WENO3", "WENO5"])
def test_lie_derivative_upwind_and_weno(recon):
    topo = dl.StagTopology((10, 8), boundary=dl.Boundary.PERIODIC, stencil_width=3)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    X = random_form(M.space(1, dl.Orientation.TWISTED), 3)
    s = dl.ExtrusionScheme(getattr(dl.Reconstruction, recon))
    for k in (0, 1, 2):
        V = M.space(k, dl.Orientation.STRAIGHT)
        L = dl.LieDerivative(X, V, s)
        assert L.name.startswith("L_X(")
        a = random_form(V, 4)
        La = L(a)
        # The Jacobian reproduces L_X a at a; for upwind it is L_X itself.
        J = L.jacobian(a)
        r = J(a)
        r -= La
        assert r.norm("max") < 1e-12 * (1 + La.norm("max"))
        if s.is_linear_in_form:
            b = random_form(V, 5)
            r = dl.lie_derivative(X, V, s)(b)
            r -= L(b)
            assert r.norm("max") < 1e-12
        else:
            with pytest.raises(TypeError):
                dl.lie_derivative(X, V, s)
        # d L_X = L_X d, exactly.
        if k < 2:
            d = dl.ExteriorDerivative(V)
            lhs = d(La)
            lhs -= dl.LieDerivative(X, d.range, s)(d(a))
            assert lhs.norm("max") < 1e-11 * (1 + La.norm("max"))


def test_natural_boundary_data():
    M = manifold(2, 6, boundary=dl.Boundary.GHOSTED)
    V = M.space(0, dl.Orientation.TWISTED)
    g = lambda x, y: math.exp(x) * (1 + y)  # noqa: E731
    u = V.from_function(g, order=8)
    u.set_boundary_values(dl.BoundaryRegion.all(), g, order=8)
    assert u.has_boundary_values
    d = dl.ExteriorDerivative(V)
    want = d.range.from_function(
        lambda x, y: [math.exp(x) * (1 + y), math.exp(x)], order=8, kind=dl.FieldKind.ONE_FORM
    )
    got = d(u.copy())
    got -= want
    assert got.norm("max") < 1e-12
    lift = d(u.boundary_lift())
    assert lift.norm("max") > 0
    u.clear_boundary_values()
    assert not u.has_boundary_values


@pytest.mark.parametrize("mapping", MAPPINGS)
def test_covariant_exterior_derivative(mapping):
    M = manifold(3, 4, boundary=dl.Boundary.GHOSTED, mapping=mapping)
    T = dl.Bundle.tangent(3)
    c = M.connection(T)
    assert c.is_trivial and c.is_flat and c.bundle == T
    V0 = M.space(0, dl.Orientation.STRAIGHT, T)
    d0 = dl.CovariantExteriorDerivative(V0)
    d1 = dl.CovariantExteriorDerivative(d0.range)
    x = random_form(V0, 3)
    assert d1(d0(x)).norm("max") < 1e-13
    # The trivial connection: d on each fiber component.
    R = M.space(0, dl.Orientation.STRAIGHT, dl.Bundle.trivial(3))
    xr = R.zeros()
    xr.vec.setArray(x.vec.getArray())
    y = dl.ExteriorDerivative(R)(xr)
    assert np.max(np.abs(y.vec.getArray() - d0(x).vec.getArray())) == 0
    # Exact pairing adjoint on the dual (cotangent) bundle.
    assert V0.dual_space().type.bundle == dl.Bundle.cotangent(3)
    adj = d0.pairing_adjoint()
    b = random_form(d0.range.dual_space(), 4)
    lhs = dl.TopologicalPairing(d0.range)(d0(x), b)
    rhs = dl.TopologicalPairing(V0)(x, adj(b))
    assert abs(lhs - rhs) < 1e-12 * (1 + abs(lhs))
    with pytest.raises(TypeError):
        dl.ExteriorDerivative(V0)


@pytest.mark.parametrize("mapping", MAPPINGS)
def test_boundary_pairing_star_and_inner_product(mapping):
    M = manifold(2, 6, boundary=dl.Boundary.GHOSTED, mapping=mapping)
    primal = dl.Orientation.STRAIGHT if mapping == MAPPINGS[0] else dl.Orientation.TWISTED
    V0 = M.space(0, primal)
    B0 = V0.boundary_space()
    assert B0.is_boundary and not V0.is_boundary
    assert B0 is M.boundary_space(0, primal)
    assert B0.global_size == 24  # boundary vertices of a 6 x 6 grid
    assert not B0.same_type_as(V0)
    d = dl.ExteriorDerivative(V0)
    Pb = dl.BoundaryTopologicalPairing(B0)
    W = d.range.dual_space()
    assert Pb.right.same_type_as(W.boundary_space())
    a = random_form(V0, 1)
    b = random_form(W, 2)
    b.set_boundary_values(dl.BoundaryRegion.all(), lambda x, y: [math.sin(3 * x + 2 * y), x * y],
                          kind=dl.FieldKind.N_MINUS_ONE_FORM)
    # <d a, b> = -<a, d b> + <tr a, b|boundary>_boundary for a 0-form a.
    T = dl.Trace(V0)
    ta, gb = T(a), b.boundary_values()
    assert ta.space.same_type_as(B0) and gb.space.same_type_as(Pb.right)
    lhs = dl.TopologicalPairing(d.range)(d(a), b)
    rhs = -dl.TopologicalPairing(V0)(a, dl.ExteriorDerivative(W)(b)) + Pb(ta, gb)
    assert abs(lhs - rhs) < 1e-12 * (1 + abs(lhs))
    assert abs(dl.BoundaryTopologicalPairing(V0)(a, b) - Pb(ta, gb)) < 1e-14
    # Boundary data round trip.
    c = W.zeros()
    c.set_boundary_values(gb)
    assert np.abs(c.boundary_values().to_numpy() - gb.to_numpy()).max() < 1e-14
    # The boundary star: diagonal, assembled, inverted exactly.
    S = dl.BoundaryHodgeStar(V0)
    assert S.domain.same_type_as(B0) and S.is_diagonal
    one = B0.zeros()
    one.vec.set(1.0)
    assert abs(Pb(one, S(one)) - 4.0) < 1e-12  # the perimeter of the unit square
    assert abs(dl.BoundaryInnerProduct(V0)(one, one) - 4.0) < 1e-12
    A = S.assemble()
    assert A.getSize() == (24, 24)
    back = dl.inverse(S)(S(ta))
    assert np.abs(back.to_numpy() - ta.to_numpy()).max() < 1e-14
    # star star = (-1)^(k(n-1-k)) = 1 on boundary 0-forms in 2D.
    again = dl.BoundaryHodgeStar(S.range)(S(ta))
    assert again.space.same_type_as(B0)
    assert np.abs(again.to_numpy() - ta.to_numpy()).max() < 1e-14
    I = dl.BoundaryInnerProduct(B0)
    assert abs(I(ta, ta) - Pb(ta, I.mass(ta))) < 1e-12
    # The interior inner product: (1, 1) is the area.
    Ip = dl.InnerProduct(V0)
    one_d = V0.zeros()
    one_d.vec.set(1.0)
    assert abs(Ip(one_d, one_d) - 1.0) < 1e-12
    assert abs(Ip(a, a) - dl.TopologicalPairing(V0)(a, Ip.mass(a))) < 1e-12
    with pytest.raises(TypeError):
        dl.HodgeStar(B0)


needs_hdf5 = pytest.mark.skipif(not dl.CheckpointFile.available(), reason="DecLib++ built without HDF5")


@needs_hdf5
def test_checkpoint_round_trip_and_time_series(tmp_path):
    M = manifold(2, 6, boundary=dl.Boundary.GHOSTED)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    V1 = M.space(1, dl.Orientation.TWISTED, dl.Bundle.trivial(2))
    u, w = random_form(V0, 1), random_form(V1, 2)
    path = tmp_path / "run.h5"
    with dl.CheckpointFile(path, "w") as f:
        f.save(M, "mesh")
        f.save(w, "w")
        for s in range(4):
            v = u.copy()
            v *= 1.0 + s
            with f.step(0.25 * s):
                f.save(v, "u")
        with pytest.raises(RuntimeError):
            f.save(w, "w")
    with dl.CheckpointFile(path, "a") as f:
        M2 = f.load_manifold("mesh")
        u2 = M2.space(0, dl.Orientation.STRAIGHT)
        last = f.load(u2, "u")
        last *= 5.0 / 4.0
        f.save(last, "u", time=1.0)
    with dl.CheckpointFile(path) as f:
        assert f.manifolds() == ["mesh"]
        assert f.forms() == ["u", "w"]
        assert f.form_type("w") == V1.type
        assert f.mesh_of("u") == "mesh"
        assert f.steps("u") == 5 and f.steps("w") == 0
        assert f.times("u") == pytest.approx([0.0, 0.25, 0.5, 0.75, 1.0])
        M3 = f.load_manifold("mesh")
        w3 = f.load(M3.space(1, dl.Orientation.TWISTED, dl.Bundle.trivial(2)), "w")
        assert np.array_equal(w3.to_numpy(), w.to_numpy())
        for s in (0, 2, -1):
            us = f.load(M3.space(0, dl.Orientation.STRAIGHT), "u", step=s)
            assert np.allclose(us.to_numpy(), (1.0 + (s % 5)) * u.to_numpy(), rtol=0, atol=1e-14)
        u_half = f.load_at_time(M3.space(0, dl.Orientation.STRAIGHT), "u", 0.5)
        assert np.allclose(u_half.to_numpy(), 3.0 * u.to_numpy(), rtol=0, atol=1e-14)
        with pytest.raises(TypeError):
            f.load(M3.space(0, dl.Orientation.TWISTED), "u")
    with dl.CheckpointFile(path, "a") as f:
        f.truncate("u", 2)
        assert f.steps("u") == 2


def test_proxy_reconstruction():
    topo = dl.StagTopology((16, 16))
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    V1 = M.space(1, dl.Orientation.STRAIGHT)
    tV1 = M.space(1, dl.Orientation.TWISTED)

    def field(x, y):
        return (1.5, -0.5)

    for space, kind in ((V1, dl.FieldKind.ONE_FORM), (tV1, dl.FieldKind.N_MINUS_ONE_FORM)):
        f = space.from_vector_field(field, kind=kind)
        for at in (dl.ProxyLocation.CELLS, dl.ProxyLocation.VERTICES):
            R = dl.ProxyReconstruction(space, kind, at)
            p = R(f)
            assert p.space is R.range
            assert R.range.type.degree == 0 and R.range.type.bundle.rank == 2
            expected_complex = dl.Complex.DUAL if at is dl.ProxyLocation.CELLS else dl.Complex.PRIMAL
            assert R.range.complex == expected_complex
            values = p.to_numpy().reshape(-1, 2)
            assert np.allclose(values, [1.5, -0.5], atol=1e-13)
    q = dl.reconstruct_proxy(V1.from_vector_field(field, kind=dl.FieldKind.ONE_FORM), dl.FieldKind.ONE_FORM)
    assert np.allclose(q.to_numpy().reshape(-1, 2), [1.5, -0.5], atol=1e-13)
    with pytest.raises(TypeError):
        dl.ProxyReconstruction(V1, dl.FieldKind.COMPONENTS)


def test_mgd_proxy_reconstruction():
    # Orders 4 and 6 reconstruct in the MGD basis: exact for polynomials of degree order - 2.
    topo = dl.StagTopology((10, 10), boundary=dl.Boundary.GHOSTED)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    V1 = M.space(1, dl.Orientation.STRAIGHT)
    for order, f in ((4, lambda x, y: x * x - 2 * x * y + 0.5), (6, lambda x, y: x**4 - x * y**3 + y)):
        R = dl.ProxyReconstruction(V0, dl.FieldKind.COMPONENTS, dl.ProxyLocation.CELLS, order)
        assert R.order == order
        p = R(V0.from_function(f, order=10))
        exact = R.range.from_function(f, order=10)
        p -= exact
        assert p.norm("max") < 1e-11
        u = V1.from_vector_field(lambda x, y: (x * y, x - y * y), kind=dl.FieldKind.ONE_FORM, order=10)
        q = dl.reconstruct_proxy(u, dl.FieldKind.ONE_FORM, dl.ProxyLocation.VERTICES, order=order)
        values = q.to_numpy().reshape(-1, 2)
        for a, c in enumerate((lambda x, y: x * y, lambda x, y: x - y * y)):
            assert np.allclose(values[:, a], V0.from_function(c, order=10).to_numpy(), atol=1e-11)
    with pytest.raises(TypeError):
        dl.ProxyReconstruction(V0, dl.FieldKind.COMPONENTS, dl.ProxyLocation.CELLS, 3)


@needs_hdf5
def test_checkpoint_layout_and_xdmf(tmp_path):
    h5py = pytest.importorskip("h5py")
    topo = dl.StagTopology((4, 3), boundary=(dl.Boundary.GHOSTED, dl.Boundary.PERIODIC))
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo, lengths=(2.0, 1.0)))
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    u = V0.from_function(lambda x, y: x + 10 * y)
    V1 = M.space(1, dl.Orientation.STRAIGHT)
    w = V1.from_vector_field(lambda x, y: (1.0, 0.0), kind=dl.FieldKind.ONE_FORM)
    path = tmp_path / "layout.h5"
    with dl.CheckpointFile(path, "w") as f:
        f.save(M, "mesh")
        f.save(u, "u")
        f.save(w, "w")
        f.save(dl.reconstruct_proxy(w, dl.FieldKind.ONE_FORM), "w_cells")
        f.write_xdmf(tmp_path / "layout.xmf")
    with h5py.File(path, "r") as h:
        assert h.attrs["declib_format_version"] == 2
        mesh = h["meshes/mesh"]
        assert list(mesh.attrs["cells"]) == [4, 3]
        assert mesh.attrs["boundary"].decode() == "ghosted,periodic"
        # Vertex values in natural order (y slowest), with plane y = 3 repeating plane 0.
        vert = h["forms/u/vertex"][...]
        assert vert.shape == (4, 5)
        hx, hy = 0.5, 1.0 / 3.0
        for j in range(3):
            for i in range(5):
                assert vert[j, i] == pytest.approx(i * hx + 10 * j * hy)
        assert np.array_equal(vert[3], vert[0])
        assert h["forms/w/edge_x"].shape == (4, 4)  # x-edges on the 3 + 1 y-planes
        assert h["forms/w/edge_y"].shape == (3, 5)
        assert np.allclose(h["forms/w/edge_x"][...], hx)
        assert h["forms/w_cells/element"].shape == (3, 4, 2)
    xdmf = (tmp_path / "layout.xmf").read_text()
    assert "2DCoRectMesh" in xdmf and 'Name="u"' in xdmf and 'Name="w_cells_0"' in xdmf
    assert 'Name="w"' not in xdmf


@pytest.mark.parametrize("mapping", MAPPINGS)
def test_boundary_exterior_derivative(mapping):
    M = manifold(3, 4, boundary=dl.Boundary.GHOSTED, mapping=mapping)
    for o in (dl.Orientation.STRAIGHT, dl.Orientation.TWISTED):
        B0 = M.boundary_space(0, o)
        d0 = dl.BoundaryExteriorDerivative(B0)
        d1 = dl.BoundaryExteriorDerivative(d0.range)
        assert d0.range.is_boundary and d0.range.type.degree == 1
        a = random_form(B0, 3)
        assert d1(d0(a)).norm("max") < 1e-12
        # Stokes on the boundary: d of a linear function is exact.
        f = B0.from_function(lambda x, y, z: 2 * x - y + 3 * z)
        df = d0.range.from_function(lambda x, y, z: (2.0, -1.0, 3.0))
        diff = d0(f)
        diff -= df
        assert diff.norm("max") < 1e-12
    # tr d = d tr for primal-hosted forms.
    primal = dl.Orientation.STRAIGHT if mapping == MAPPINGS[0] else dl.Orientation.TWISTED
    V0 = M.space(0, primal)
    u = random_form(V0, 4)
    lhs = dl.Trace(M.space(1, primal))(dl.ExteriorDerivative(V0)(u))
    rhs = dl.BoundaryExteriorDerivative(V0)(dl.Trace(V0)(u))
    lhs -= rhs
    assert lhs.norm("max") < 1e-12
    with pytest.raises(TypeError):
        dl.BoundaryExteriorDerivative(M.boundary_space(2, primal))


@pytest.mark.parametrize("mapping", MAPPINGS)
def test_boundary_mean_and_boundary_values_node(mapping):
    M = manifold(2, 6, boundary=dl.Boundary.GHOSTED, mapping=mapping)
    for o in (dl.Orientation.STRAIGHT, dl.Orientation.TWISTED):
        V = M.space(0, o)
        B = V.boundary_space()
        mean = dl.BoundaryMean(V)
        assert mean.range.is_boundary and mean.range.type.degree == 1
        one = mean(B.from_function(lambda x, y: 1.0))
        assert abs(one.norm("max") - 1) < 1e-14 and abs(one.norm() ** 2 - mean.range.global_size) < 1e-10
        # The values on the boundary as a node: the trace, or the natural data put there.
        x, g = dl.Expr.argument(V, "x"), random_form(B, 7)
        u = random_form(V, 8)
        dual = mapping == MAPPINGS[0] if o == dl.Orientation.TWISTED else mapping != MAPPINGS[0]
        if dual:
            G = dl.ComposedOperator(dl.boundary_values(dl.with_boundary_values(x, dl.Expr.parameter(g, "g"))), [x])
            diff = G(u)
            diff -= g
        else:
            diff = dl.ComposedOperator(dl.boundary_values(x), [x])(u)
            diff -= dl.Trace(V)(u)
        assert diff.norm("max") < 1e-14
    with pytest.raises(TypeError):
        dl.BoundaryMean(M.boundary_space(1, dl.Orientation.STRAIGHT))


def test_essential_condition_from_boundary_form():
    M = manifold(2, 6, boundary=dl.Boundary.GHOSTED)
    V0 = M.space(0, dl.Orientation.STRAIGHT)
    f = lambda x, y: math.sin(2 * x) + y * y  # noqa: E731
    g = dl.Trace(V0)(V0.from_function(f))
    systems = []
    for value in (f, g):
        V = V0.with_essential([dl.EssentialCondition(dl.BoundaryRegion.all(), value)])
        A = dl.hodge_laplacian(V).assemble()
        b, x = V.from_function(lambda x, y: 1.0), V.zeros()
        dl.apply_essential(V, A, x, b)
        systems.append((x.to_numpy(), b.to_numpy()))
    assert np.abs(systems[0][0] - systems[1][0]).max() < 1e-12
    assert np.abs(systems[0][1] - systems[1][1]).max() < 1e-10
    with pytest.raises(TypeError):
        V0.with_essential([dl.EssentialCondition(dl.BoundaryRegion.all(), M.boundary_space(1, dl.Orientation.STRAIGHT).zeros())])


def test_lie_derivative_of_bundle_valued_forms():
    topo = dl.StagTopology((8, 8), boundary=dl.Boundary.PERIODIC, stencil_width=3)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    X = random_form(M.space(1, dl.Orientation.TWISTED), 3)
    s = dl.ExtrusionScheme(dl.Reconstruction.WENO5)
    # Trivial bundles: each component is advected like a scalar.
    V = M.space(1, dl.Orientation.STRAIGHT, dl.Bundle.trivial(2))
    S = M.space(1, dl.Orientation.STRAIGHT)
    a = random_form(V, 4)
    La = dl.LieDerivative(X, V, s)(a).to_numpy().reshape(-1, 2)
    LS = dl.LieDerivative(X, S, s)
    for c in range(2):
        ac = S.zeros()
        ac.vec.array[:] = a.to_numpy().reshape(-1, 2)[:, c]
        assert abs(La[:, c] - LS(ac).to_numpy()).max() < 1e-12
    # Tangent and cotangent bundles add the velocity-gradient term; its
    # Picard Jacobian still reproduces L_X a at a.
    for bundle in (dl.Bundle.tangent(2), dl.Bundle.cotangent(2)):
        V = M.space(0, dl.Orientation.STRAIGHT, bundle)
        L = dl.LieDerivative(X, V, s)
        a = random_form(V, 5)
        r = L.jacobian(a)(a)
        r -= L(a)
        assert r.norm("max") < 1e-12
        L4 = dl.LieDerivative(X, V, s, gradient_order=4)
        r = L4.jacobian(a)(a)
        r -= L4(a)
        assert r.norm("max") < 1e-12
    assert dl.VelocityGradient(X.space, M.space(1, dl.Orientation.STRAIGHT), order=4).range.type.bundle.rank == 4
    G = dl.VelocityGradient(X.space, M.space(1, dl.Orientation.STRAIGHT))
    assert G.range.type.bundle.rank == 4
    assert G(X).space is G.range
    with pytest.raises(TypeError):
        dl.VelocityGradient(M.space(1, dl.Orientation.STRAIGHT), M.space(0, dl.Orientation.STRAIGHT))


def test_smooth_upwind_switch():
    s = dl.ExtrusionScheme(dl.Reconstruction.WENO5, upwind_switch=dl.UpwindSwitch.TANH, switch_width=0.1)
    assert s.name == "extrusion-weno5-tanh"
    assert dl.ExtrusionScheme(upwind_switch=dl.UpwindSwitch.TANH, switch_width=0.1).name == "extrusion-centered"
    with pytest.raises(ValueError):
        dl.ExtrusionScheme(dl.Reconstruction.UPWIND, upwind_switch=dl.UpwindSwitch.ALGEBRAIC)
    # Far from u = 0 compared with the width the switch is the sign.
    M = manifold(1, 32)
    X = M.space(0, dl.Orientation.TWISTED).from_function(lambda x: 0.7 + 0.2 * np.sin(2 * np.pi * x))
    V = M.space(1, dl.Orientation.STRAIGHT)
    a = random_form(V, 1)
    sign = dl.InteriorProduct(X.space, V, dl.ExtrusionScheme(dl.Reconstruction.UPWIND))(X, a)
    tanh = dl.InteriorProduct(X.space, V, dl.ExtrusionScheme(dl.Reconstruction.UPWIND, upwind_switch=dl.UpwindSwitch.TANH,
                                                             switch_width=1e-3))(X, a)
    tanh -= sign
    assert tanh.norm("max") < 1e-12


def test_adjoint_fiber_does_no_work():
    topo = dl.StagTopology((8, 8), boundary=dl.Boundary.PERIODIC, stencil_width=3)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    V = M.space(2, dl.Orientation.TWISTED, dl.Bundle.cotangent(2))
    u = random_form(V.dual_space(), 1)
    m = random_form(V, 2)
    for s in (dl.ExtrusionScheme(), dl.ExtrusionScheme(dl.Reconstruction.WENO5)):
        L = dl.LieDerivative(u, V, s, fiber="adjoint")
        Lm = L(m)
        assert abs(dl.TopologicalPairing(V)(Lm, u)) < 1e-11 * Lm.norm("max")
        assert "adjoint" in L.name
    with pytest.raises(ValueError):
        dl.LieDerivative(u, V, dl.ExtrusionScheme(), fiber="other")
    with pytest.raises(TypeError):
        dl.LieDerivative(u, M.space(2, dl.Orientation.TWISTED), dl.ExtrusionScheme(), fiber="adjoint")


def test_density_weighted_velocity():
    M = manifold(2, 8)
    FS, RS = M.space(1, dl.Orientation.TWISTED), M.space(2, dl.Orientation.TWISTED)
    rho = RS.from_function(lambda x, y: 1.5 + 0.5 * np.sin(2 * np.pi * x))
    F = random_form(FS, 3)
    X = dl.DensityWeightedVelocity(FS, RS)(F, rho)
    s = dl.ExtrusionScheme()
    # i_X rho = F for the centered scheme, and L_{F/rho_bar} rho = dF.
    r = dl.InteriorProduct(FS, RS, s)(X, rho)
    r -= F
    assert r.norm("max") < 1e-12 * F.norm("max")
    L = dl.LieDerivative(F, RS, s, density=rho)
    r = L(rho)
    r -= dl.ExteriorDerivative(FS)(F)
    assert r.norm("max") < 1e-11 * F.norm("max")
    v = L.velocity()
    v -= X
    assert v.norm("max") < 1e-14 * X.norm("max")


def test_fourth_order_and_advected_density():
    topo = dl.StagTopology((8, 8), boundary=dl.Boundary.PERIODIC, stencil_width=3)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    FS, RS = M.space(1, dl.Orientation.TWISTED), M.space(2, dl.Orientation.TWISTED)
    rho = RS.from_function(lambda x, y: 1.5 + 0.5 * np.sin(2 * np.pi * x))
    F = random_form(FS, 3)
    w = dl.DensityWeightedVelocity(FS, RS, order=4)
    assert w.order == 4
    X = w(F, rho)
    # The derivative in rho against a difference quotient.
    v = random_form(RS, 4)
    v *= 1e-3 * rho.norm("max")
    rp = rho.copy()
    rp += v
    d = w(F, rp)
    d -= X
    d -= w.jacobian(F, rho)(v)
    assert d.norm("max") < 1e-4 * X.norm("max")
    # The advected density: at rho, the operator with density=rho.
    s = dl.ExtrusionScheme(dl.Reconstruction.UPWIND)
    La = dl.LieDerivative(F, RS, s, advected_density=True, density_order=4)
    Lp = dl.LieDerivative(F, RS, s, density=rho, density_order=4)
    r = La(rho)
    r -= Lp(rho)
    assert r.norm("max") < 1e-12 * (1 + Lp(rho).norm("max"))
    assert "F/rho(alpha)" in La.name
    with pytest.raises(TypeError):
        dl.DensityWeightedVelocity(FS, RS, order=3)
    with pytest.raises(TypeError):
        dl.LieDerivative(F, RS, s, density=rho, advected_density=True)


def test_inflow_data_on_an_open_grid():
    # A constant velocity on an open box: with exterior values (inflow data)
    # L_X a matches the exact X . grad a up to the boundary; without them
    # the inflow faces read zero.
    topo = dl.StagTopology((32, 32), boundary=dl.Boundary.GHOSTED, stencil_width=2)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    XS = M.space(1, dl.Orientation.TWISTED)
    c = (0.7, -0.4)
    X = XS.from_vector_field(lambda x, y: c, kind=dl.FieldKind.N_MINUS_ONE_FORM)
    X.set_exterior_values(lambda x, y: c, kind=dl.FieldKind.N_MINUS_ONE_FORM)
    assert X.has_exterior_values
    V = M.space(0, dl.Orientation.STRAIGHT)
    f = lambda x, y: np.sin(2 * np.pi * x + 0.3) * np.cos(2 * np.pi * y)
    want = V.from_function(lambda x, y: 2 * np.pi * (c[0] * np.cos(2 * np.pi * x + 0.3) * np.cos(2 * np.pi * y)
                                                     - c[1] * np.sin(2 * np.pi * x + 0.3) * np.sin(2 * np.pi * y)))
    L = dl.LieDerivative(X, V, dl.ExtrusionScheme(dl.Reconstruction.UPWIND))
    a = V.from_function(f)
    without = L(a)
    without -= want
    a.set_exterior_values(f)
    with_data = L(a)
    with_data -= want
    assert with_data.norm("max") < 0.2 * without.norm("max")
    b = V.zeros()
    b.set_exterior_values(a)
    assert b.has_exterior_values
    b.clear_exterior_values()
    assert not b.has_exterior_values


@pytest.mark.parametrize("n", [1, 2, 3])
def test_high_order_hodge_star(n):
    # Eight cells in 1D: four ranks need two cells each for the stencil width.
    topo = dl.StagTopology((8 if n == 1 else 6,) * n, boundary=dl.Boundary.PERIODIC, stencil_width=2)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    for order in (4, 6):
        for variant in (dl.HighOrderVariant.PAM, dl.HighOrderVariant.FULL):
            h = dl.HodgeOptions.high_order(order, variant)
            for k in range(n + 1):
                s = dl.HodgeStar(M.space(k, dl.Orientation.STRAIGHT), h)
                s2 = dl.HodgeStar(s.range, h)
                x = random_form(s.domain)
                y = s2(s(x))
                y.axpy(-(-1) ** (k * (n - k)), x)
                assert y.norm("max") < 1e-9
            # Reversing a pair's sparse direction keeps star star = +-1.
            flipped = dl.HodgeOptions.high_order(order, variant)
            flipped.sparse_from = tuple(dl.Complex.DUAL if ks >= n - ks else dl.Complex.PRIMAL for ks in range(4))
            s = dl.HodgeStar(M.space(0, dl.Orientation.STRAIGHT), flipped)
            x = random_form(s.domain)
            y = dl.HodgeStar(s.range, flipped)(s(x))
            y -= x
            assert y.norm("max") < 1e-9
    # The codifferential is the adjoint of d in the high-order inner products.
    h = dl.HodgeOptions.high_order(4, dl.HighOrderVariant.FULL)
    for k in range(n):
        V, W = M.space(k, dl.Orientation.STRAIGHT), M.space(k + 1, dl.Orientation.STRAIGHT)
        a, b = random_form(V, 1), random_form(W, 2)
        lhs = dl.InnerProduct(W, h)(dl.ExteriorDerivative(V)(a), b)
        rhs = dl.InnerProduct(V, h)(a, dl.codifferential(W, h)(b))
        assert lhs == pytest.approx(rhs, rel=1e-8, abs=1e-8)


def test_high_order_hodge_star_bounded():
    # Symmetric truncation (uniform layouts) and the wall closures (shifted layouts, 12 cells at
    # order 6) keep star star = +-1 at the walls.
    for layout in dl.AxisLayout:
        cells = (12, 12) if "shifted" in layout else (8, 6)
        topo = dl.StagTopology(cells, boundary=dl.Boundary.GHOSTED, stencil_width=2)
        M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo, layout=(layout,) * 2))
        for k in range(3):
            h = dl.HodgeOptions.high_order(6, dl.HighOrderVariant.FULL)
            s = dl.HodgeStar(M.space(k, dl.Orientation.STRAIGHT), h)
            x = random_form(s.domain)
            y = dl.HodgeStar(s.range, h)(s(x))
            y.axpy(-(-1) ** (k * (2 - k)), x)
            assert y.norm("max") < 1e-9


def test_sbp_hodge_star():
    # The SBP variant on periodic and bounded grids of both uniform layouts: star star = +-1, the
    # inverse of the primal 0-form star applied directly, and the codifferential adjoint to d.
    for layout, order, cells, width in (("uniform_primal", 4, (12, 10), 3), ("uniform_dual", 4, (12, 10), 3),
                                        ("uniform_primal", 6, (20, 14), 5), ("uniform_dual", 6, (28, 18), 7)):
        for boundary in (dl.Boundary.PERIODIC, dl.Boundary.GHOSTED):
            topo = dl.StagTopology(cells, boundary=boundary, stencil_width=width)
            M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo, layout=(layout,) * 2))
            h = dl.HodgeOptions.high_order(order, dl.HighOrderVariant.SBP)
            for k in range(3):
                s = dl.HodgeStar(M.space(k, dl.Orientation.STRAIGHT), h)
                s2 = dl.HodgeStar(s.range, h)
                assert s.is_sparse and s2.is_sparse == (k == 0)
                x = random_form(s.domain)
                y = s2(s(x))
                y.axpy(-(-1) ** (k * (2 - k)), x)
                assert y.norm("max") < 1e-8
            for k in range(2):
                V, W = M.space(k, dl.Orientation.STRAIGHT), M.space(k + 1, dl.Orientation.STRAIGHT)
                a, b = random_form(V, 1), random_form(W, 2)
                lhs = dl.InnerProduct(W, h)(dl.ExteriorDerivative(V)(a), b)
                rhs = dl.InnerProduct(V, h)(a, dl.codifferential(W, h)(b))
                assert lhs == pytest.approx(rhs, rel=1e-8, abs=1e-8)
    # Errors: a shifted layout, too few cells, a narrow stencil, a dual sparse direction.
    # Each rank checks them on a grid of its own: nine cells are too few to split over four ranks.
    h = dl.HodgeOptions.high_order(4, dl.HighOrderVariant.SBP)
    for layout, cells, width in (("shifted_dual", (12,), 3), ("uniform_primal", (9,), 3),
                                 ("uniform_primal", (12,), 2)):
        topo = serial_topology(cells, boundary=dl.Boundary.GHOSTED, stencil_width=width)
        M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo, layout=(layout,)))
        with pytest.raises(TypeError):
            dl.HodgeStar(M.space(1, dl.Orientation.STRAIGHT), h)
    flipped = dl.HodgeOptions.high_order(4, dl.HighOrderVariant.SBP)
    flipped.sparse_from = (None, dl.Complex.DUAL, None, None)
    topo = dl.StagTopology((12,), boundary=dl.Boundary.GHOSTED, stencil_width=3)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    with pytest.raises(TypeError):
        dl.HodgeStar(M.space(1, dl.Orientation.STRAIGHT), flipped)


def test_sbp_boundary_star_and_data():
    # The SBP boundary star: sparse and SPD from primal-hosted forms, star star = +-1, and the
    # pairing of ones with its image the boundary measure. The natural data and the dual-side
    # reduction of the variant agree with the star of the de Rham map for linear fields.
    h = dl.HodgeOptions.high_order(4, dl.HighOrderVariant.SBP)
    topo = dl.StagTopology((12, 10), boundary=dl.Boundary.GHOSTED, stencil_width=3)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    for k in range(2):
        B = M.boundary_space(k, dl.Orientation.STRAIGHT)
        S = dl.BoundaryHodgeStar(B, h)
        assert not S.is_diagonal
        T = dl.BoundaryHodgeStar(S.range, h)
        x = random_form(B, 3)
        y = T(S(x))
        y.axpy(-(-1) ** (k * (1 - k)), x)
        assert y.norm("max") < 1e-8
        A = S.assemble()
        assert (A - A.transpose()).norm() < 1e-12 * A.norm()
        if k == 0:
            one = B.zeros()
            one.vec.set(1.0)
            assert abs(dl.BoundaryTopologicalPairing(B)(one, S(one)) - 4.0) < 1e-12
    with pytest.raises(TypeError):
        dl.BoundaryHodgeStar(dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo, layout=("shifted_dual",) * 2))
                             .boundary_space(0, dl.Orientation.STRAIGHT), h)
    # Dual-hosted 0-forms: the reduction is the star of the de Rham map of the partner for a
    # linear field, and the de Rham map for the diagonal star.
    V = dl.HodgeStar(M.space(2, dl.Orientation.STRAIGHT), h).range
    P = dl.HodgeStar(V, h).range
    def lin(x, y):
        return [0.3 + 0.7 * x - 0.4 * y]
    got = dl.star_reduction(V, lin, h)
    want = dl.HodgeStar(P, h)(P.from_function(lin))
    want.axpy(-1.0, got)
    assert want.norm("max") < 1e-10
    plain = dl.star_reduction(V, lin, dl.HodgeScheme.DIAGONAL)
    plain.axpy(-1.0, V.from_function(lin))
    assert plain.norm("max") < 1e-12
    # Natural data with a scheme: the de Rham map for the diagonal star, norm-weighted values
    # for the SBP variant.
    w = V.zeros()
    w.set_boundary_values(dl.BoundaryRegion.all(), lin, scheme=dl.HodgeScheme.DIAGONAL)
    r = V.zeros()
    r.set_boundary_values(dl.BoundaryRegion.all(), lin)
    assert np.abs(w.boundary_values().to_numpy() - r.boundary_values().to_numpy()).max() < 1e-14
    s = V.zeros()
    s.set_boundary_values(dl.BoundaryRegion.all(), lin, scheme=h)
    assert np.abs(s.boundary_values().to_numpy()).max() > 0


def test_high_order_hodge_star_errors():
    topo = dl.StagTopology((6, 6), boundary=dl.Boundary.PERIODIC)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    with pytest.raises(TypeError):
        dl.HodgeStar(M.space(1, dl.Orientation.STRAIGHT), dl.HodgeOptions.high_order(6))
    with pytest.raises(TypeError):
        dl.HodgeStar(M.space(1, dl.Orientation.STRAIGHT), dl.HodgeOptions.high_order(3))


def _perturbed(eps=0.04):
    """x = xi + eps * prod_b sin(2 pi xi_b) (1, ..., 1) and its Jacobian, batched."""

    def m(xi):
        return xi + eps * np.prod(np.sin(2 * np.pi * xi), axis=1, keepdims=True)

    def jac(xi):
        n = xi.shape[1]
        J = np.repeat(np.eye(n)[None], xi.shape[0], axis=0)
        for b in range(n):
            d = 2 * np.pi * np.cos(2 * np.pi * xi[:, b])
            for c in range(n):
                if c != b:
                    d = d * np.sin(2 * np.pi * xi[:, c])
            J[:, :, b] += eps * d[:, None]
        return J

    return m, jac


def test_analytic_geometry():
    topo = dl.StagTopology((5, 4), boundary=dl.Boundary.PERIODIC)
    m, jac = _perturbed()
    geom = dl.AnalyticGeometry(topo, m, jacobian=jac)
    assert not geom.is_orthogonal and geom.has_jacobian
    assert geom.dual_placement == dl.DualPlacement.REFERENCE_CENTRE
    assert geom.period_shift(0) == pytest.approx((1.0, 0.0))
    xi = np.array([[0.1, 0.3], [0.7, 0.2]])
    assert geom.map(xi) == pytest.approx(m(xi))
    fd = dl.AnalyticGeometry(topo, m)
    assert not fd.has_jacobian
    assert fd.jacobian(xi) == pytest.approx(jac(xi), abs=1e-10)
    # Stokes for the de Rham map on the curved grid.
    M = dl.DiscreteManifold(topo, geom)
    d = dl.ExteriorDerivative(M.space(0, dl.Orientation.STRAIGHT))
    f = lambda x, y: math.sin(2 * math.pi * x) * math.cos(2 * math.pi * y)  # noqa: E731
    df = lambda x, y: (2 * math.pi * math.cos(2 * math.pi * x) * math.cos(2 * math.pi * y),  # noqa: E731
                       -2 * math.pi * math.sin(2 * math.pi * x) * math.sin(2 * math.pi * y))
    u = d.domain.from_function(f, order=12)
    du = d.range.from_vector_field(df, kind=dl.FieldKind.ONE_FORM, order=12)
    err = d(u)
    err -= du
    assert err.vec.norm(PETSc.NormType.INFINITY) < 1e-9
    # The diagonal star needs an orthogonal map.
    with pytest.raises(TypeError):
        dl.HodgeStar(M.space(1, dl.Orientation.STRAIGHT))
    # Orthogonal maps (polar coordinates) keep it; the dual n-cells tile the sector.
    tb = dl.StagTopology((4, 6), boundary=dl.Boundary.GHOSTED)
    polar = dl.AnalyticGeometry(
        tb, lambda xi: np.stack([xi[:, 0] * np.cos(xi[:, 1]), xi[:, 0] * np.sin(xi[:, 1])], axis=1),
        lengths=(1.0, math.pi / 2), origin=(1.0, 0.0), orthogonal=True)
    assert polar.is_orthogonal and polar.lengths == pytest.approx((1.0, math.pi / 2))
    star = dl.HodgeStar(dl.DiscreteManifold(tb, polar).space(0, dl.Orientation.STRAIGHT))
    ones = star.domain.zeros()
    ones.vec.set(1.0)
    assert star(ones).vec.sum() == pytest.approx(3 * math.pi / 4)
    with pytest.raises(RuntimeError):
        dl.AnalyticGeometry(tb, lambda xi: xi * np.array([-1.0, 1.0]))
    with pytest.raises(RuntimeError):
        dl.AnalyticGeometry(tb, m, orthogonal=True)


def test_mgd_hodge_star():
    # Options: order 0 is the scheme's default; mgd() is the order-4 Galerkin star.
    assert dl.HodgeOptions(dl.HodgeScheme.GALERKIN).order == 0
    h = dl.HodgeOptions.mgd()
    assert h.scheme == dl.HodgeScheme.GALERKIN and h.order == 4
    assert h.galerkin_variant == dl.GalerkinVariant.MASS
    m, jac = _perturbed()
    topo = dl.StagTopology((6, 6), boundary=dl.Boundary.PERIODIC)
    M = dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, m, jacobian=jac))
    for o in dl.Orientation:
        for k in range(3):
            s = dl.HodgeStar(M.space(k, o), h)
            s2 = dl.HodgeStar(s.range, h)
            x = random_form(s.domain)
            y = s2(s(x))
            y.axpy(-(-1) ** (k * (2 - k)), x)
            assert y.norm("max") < 1e-8
            # mass(): the sparse star of the pair, from either direction.
            sparse = s if s.domain.complex == dl.Complex.PRIMAL else s2
            mass = s.mass()
            assert mass.domain.type == sparse.domain.type
            u = random_form(sparse.domain, 3)
            d = mass(u)
            d -= sparse(u)
            assert d.norm("max") < 1e-12
    with pytest.raises(TypeError):
        dl.HodgeStar(M.space(0, dl.Orientation.STRAIGHT), dl.HodgeOptions.galerkin(order=3))

    # The Hodge Laplacian of 0-forms converges at order 4 (1D, periodic).
    def error(N):
        V = manifold(1, N).space(0, dl.Orientation.STRAIGHT)
        y = dl.hodge_laplacian(V, h)(V.from_function(lambda x: math.sin(2 * math.pi * x), order=10))
        exact = V.from_function(lambda x: 4 * math.pi**2 * math.sin(2 * math.pi * x), order=10)
        y -= exact
        return y.norm("max") / exact.norm("max")

    assert math.log2(error(16) / error(32)) > 3.5


def test_mass_approximate_inverse():
    m, jac = _perturbed()
    topo = dl.StagTopology((12, 12), boundary=dl.Boundary.GHOSTED)
    M = dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, m, jacobian=jac))
    h = dl.HodgeOptions.galerkin()
    V = M.space(0, dl.Orientation.STRAIGHT)  # degree 0: no pairing signs, so mass() is definite
    star = dl.HodgeStar(V, h)
    B = star.mass_approximate_inverse()
    assert B.domain.type == star.range.type and B.range.type == star.domain.type
    # The other star of the pair gives the same operator.
    other = dl.HodgeStar(star.range, h).mass_approximate_inverse()
    b = random_form(star.range, 5)
    d = B(b)
    d -= other(b)
    assert d.norm("max") < 1e-12 * B(b).norm("max")

    # M x = b with CG, far below the count of Jacobi.
    A = dl.mass(V, h)
    x = random_form(V, 7)

    def iterations(tensor):
        problem = dl.LinearProblem(A, A(x))
        if tensor:
            problem.set_approximate_inverse(B)
        solver = dl.LinearSolver(rtol=1e-12)
        solver.problem = problem
        solver.ksp.setType("cg")
        if not tensor:
            solver.ksp.getPC().setType("jacobi")
        y = dl.Form(V)
        r = solver.solve(y)
        y -= x
        assert r.converged and y.norm("max") < 1e-8
        return r.iterations

    assert iterations(True) < iterations(False) / 2
    assert star.mass_approximate_inverse([dl.BoundaryRegion.all()]) is not None
    assert dl.HodgeStar(V, dl.HodgeOptions.collocation(4)).mass_approximate_inverse() is None
    with pytest.raises(TypeError):
        dl.LinearProblem(A, A(x)).set_approximate_inverse(dl.HodgeStar(M.space(1, dl.Orientation.STRAIGHT), h))


def test_mgd_matrix_free():
    # The matrix-free mass star applies the same matrix as the assembled one.
    m, jac = _perturbed()
    topo = dl.StagTopology((10, 10), boundary=dl.Boundary.PERIODIC, stencil_width=5)
    M = dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, m, jacobian=jac))
    h = dl.HodgeOptions.mgd(4)
    hf = dl.HodgeOptions.mgd(4)
    hf.matrix_free = True
    for k in range(3):
        V = M.space(k, dl.Orientation.STRAIGHT)
        a, f = dl.HodgeStar(V, h), dl.HodgeStar(V, hf)
        x = random_form(V)
        d = f(x)
        d -= a(x)
        assert d.norm("max") < 1e-12 * a(x).norm("max")
    with pytest.raises(TypeError):
        dl.HodgeStar(M.space(1, dl.Orientation.STRAIGHT),
                     dl.HodgeOptions(dl.HodgeScheme.HIGH_ORDER, matrix_free=True))


def test_mgd_cross_paired_star():
    h = dl.HodgeOptions.mgd(4, dl.GalerkinVariant.CROSS_PAIRED)
    h.inverse_rtol = 1e-14
    m, jac = _perturbed()
    topo = dl.StagTopology((6, 6), boundary=dl.Boundary.PERIODIC)
    M = dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, m, jacobian=jac))
    for k in range(3):
        V = M.space(k, dl.Orientation.STRAIGHT)  # primal-hosted: the metric side by default
        s = dl.HodgeStar(V, h)
        s2 = dl.HodgeStar(s.range, h)
        x = random_form(V)
        y = s2(s(x))
        y.axpy(-(-1) ** (k * (2 - k)), x)
        assert y.norm("max") < 1e-8
        with pytest.raises(TypeError):
            s.assemble()
        # The cross pairing turns the star into the Galerkin mass matrix: symmetric, positive.
        P = dl.CrossPairing(V, 4)
        T = dl.TopologicalPairing(V)
        b = random_form(V, 3)
        mass = s.mass()
        assert mass.domain.type == V.type
        ab, ba = P(x, s(b)), P(b, s(x))
        assert ab == pytest.approx(ba, rel=1e-9, abs=1e-12)
        assert ab == pytest.approx(T(x, mass(b)), rel=1e-9, abs=1e-12)
        assert P(x, s(x)) > 0
        assert dl.InnerProduct(V, h)(x, b) == pytest.approx(ab, rel=1e-9, abs=1e-12)
        with pytest.raises(TypeError):
            dl.InnerProduct(s.range, h)
        C = s.cross_pairing()
        assert C.domain.type == V.type and C.range.type == s.range.type
        assert P.matrix.domain.type == V.type
        u = random_form(V, 5)
        d = C(u)
        d -= P.matrix(u)
        assert d.norm("max") < 1e-14

    # Cell integrals on both complexes: the star of the de Rham map of u is
    # the de Rham map of star u at order 4 (1D, periodic, from either side).
    def error(N, o):
        V = manifold(1, N).space(0, o)
        s = dl.HodgeStar(V, h)
        f = lambda x: math.exp(math.sin(2 * math.pi * x))
        y = s(V.from_function(f, order=12))
        want = s.range.from_function(f, order=12)
        y -= want
        return y.norm("max") / want.norm("max")

    for o in dl.Orientation:
        assert math.log2(error(16, o) / error(32, o)) > 3.7


def test_collocation_star():
    # Options: order 4, cross paired, the averaged metric stencil.
    h = dl.HodgeOptions.collocation()
    assert h.scheme == dl.HodgeScheme.COLLOCATION and h.order == 4
    assert h.collocation_variant == dl.CollocationVariant.CROSS_PAIRED
    assert h.metric_stencil == dl.MetricStencil.AVERAGED
    h.inverse_rtol = 1e-14
    hm = dl.HodgeOptions.collocation(4, dl.CollocationVariant.MASS)
    hm.inverse_rtol = 1e-14
    m, jac = _perturbed()
    topo = dl.StagTopology((8, 8), boundary=dl.Boundary.PERIODIC)
    M = dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, m, jacobian=jac))
    for k in range(3):
        V = M.space(k, dl.Orientation.STRAIGHT)  # primal-hosted: the side with the metric
        x = random_form(V)
        for opt in (h, hm):
            s = dl.HodgeStar(V, opt)
            s2 = dl.HodgeStar(s.range, opt)
            y = s2(s(x))
            y.axpy(-(-1) ** (k * (2 - k)), x)
            assert y.norm("max") < 1e-9
        s = dl.HodgeStar(V, h)
        assert not s.is_sparse and dl.HodgeStar(V, hm).is_sparse
        with pytest.raises(TypeError):
            s.assemble()
        # The cross pairing turns the star into the mass matrix: symmetric, positive.
        P = dl.CrossPairing(V, h)
        T = dl.TopologicalPairing(V)
        b = random_form(V, 3)
        mass = s.mass()
        assert mass.domain.type == V.type
        ab, ba = P(x, s(b)), P(b, s(x))
        assert ab == pytest.approx(ba, rel=1e-9, abs=1e-12)
        assert ab == pytest.approx(T(x, mass(b)), rel=1e-9, abs=1e-12)
        assert P(x, s(x)) > 0
        assert dl.InnerProduct(V, h)(x, b) == pytest.approx(ab, rel=1e-9, abs=1e-12)
        with pytest.raises(TypeError):
            dl.InnerProduct(s.range, h)
        d = mass(b)
        d -= dl.HodgeStar(V, hm)(b)
        assert d.norm("max") < 1e-13
        C = s.cross_pairing()
        assert C.domain.type == V.type and C.range.type == s.range.type
        u = random_form(V, 5)
        d = C(u)
        d -= P.matrix(u)
        assert d.norm("max") < 1e-14
        with pytest.raises(TypeError):
            dl.CrossPairing(V, hm)
        with pytest.raises(TypeError):
            dl.HodgeStar(V, hm).cross_pairing()
    V = M.space(1, dl.Orientation.STRAIGHT)
    # Orders 4 and 6 only.
    with pytest.raises(TypeError):
        dl.HodgeStar(V, dl.HodgeOptions.collocation(2))
    dl.HodgeStar(V, dl.HodgeOptions.collocation(6))  # stencil width 1 is enough
    with pytest.raises(TypeError):  # fewer than `order` cells on a periodic axis
        t5 = dl.StagTopology((5, 8), boundary=dl.Boundary.PERIODIC)
        dl.HodgeStar(dl.DiscreteManifold(t5, dl.RectilinearGeometry(t5)).space(1, dl.Orientation.STRAIGHT),
                     dl.HodgeOptions.collocation(6))
    # The other metric stencils: star star = -1 on 1-forms, symmetric and
    # positive in the cross pairing, and another matrix than Averaged.
    x, b = random_form(V), random_form(V, 3)
    for st in (dl.MetricStencil.COLLOCATED, dl.MetricStencil.SPLIT):
        hs = dl.HodgeOptions.collocation(4, stencil=st)
        hs.inverse_rtol = 1e-14
        assert hs.metric_stencil == st
        s = dl.HodgeStar(V, hs)
        y = dl.HodgeStar(s.range, hs)(s(x))
        y.axpy(1.0, x)
        assert y.norm("max") < 1e-9
        P = dl.CrossPairing(V, hs)
        assert P(x, s(b)) == pytest.approx(P(b, s(x)), rel=1e-9, abs=1e-12)
        assert P(x, s(x)) > 0
        d = s(x)
        d -= dl.HodgeStar(V, h)(x)
        assert d.norm("max") > 1e-6
    # Walls: at least 10 cells at order 4 (UniformPrimal); the star writes
    # the natural data of its result (also on the corners), so star star = 1
    # and the pairing stays symmetric.
    tb = dl.StagTopology((10, 11), boundary=dl.Boundary.GHOSTED)
    B = dl.DiscreteManifold(tb, dl.RectilinearGeometry(tb, lengths=(1.3, 0.8)))
    with pytest.raises(TypeError):
        tc = dl.StagTopology((9, 11), boundary=dl.Boundary.GHOSTED)
        dl.HodgeStar(dl.DiscreteManifold(tc, dl.RectilinearGeometry(tc)).space(1, dl.Orientation.STRAIGHT), h)
    for k in range(3):
        V = B.space(k, dl.Orientation.STRAIGHT)
        s = dl.HodgeStar(V, h)
        x, b = random_form(V), random_form(V, 3)
        y = dl.HodgeStar(s.range, h)(s(x))
        y.axpy(-(-1) ** (k * (2 - k)), x)
        assert y.norm("max") < 1e-9
        P = dl.CrossPairing(V, h)
        assert P(x, s(b)) == pytest.approx(P(b, s(x)), rel=1e-9, abs=1e-12)
    # On a rectilinear grid the Mass variant is the SBP star.
    tr = dl.StagTopology((8, 8), boundary=dl.Boundary.PERIODIC, stencil_width=2)
    R = dl.DiscreteManifold(tr, dl.RectilinearGeometry(tr, lengths=(1.3, 0.8)))
    for k in range(3):
        V = R.space(k, dl.Orientation.STRAIGHT)
        A = dl.HodgeStar(V, hm).assemble()
        S = dl.HodgeStar(V, dl.HodgeOptions.high_order(4, dl.HighOrderVariant.SBP)).assemble()
        A.axpy(-1.0, S)
        assert A.norm() < 1e-13 * S.norm()

    # Cell integrals on both complexes at the order (1D, the perturbed map, from either side).
    def error(N, o, order):
        t1 = dl.StagTopology((N,), boundary=dl.Boundary.PERIODIC, stencil_width=order // 2 - 1)
        g1 = dl.AnalyticGeometry(t1, lambda xi: xi + 0.04 * np.sin(2 * math.pi * xi))
        V = dl.DiscreteManifold(t1, g1).space(0, o)
        s = dl.HodgeStar(V, dl.HodgeOptions.collocation(order))
        f = lambda x: math.exp(math.sin(2 * math.pi * x))
        y = s(V.from_function(f, order=12))
        want = s.range.from_function(f, order=12)
        y -= want
        return y.norm("max") / want.norm("max")

    for o in dl.Orientation:
        assert math.log2(error(16, o, 4) / error(32, o, 4)) > 3.6
        assert math.log2(error(24, o, 6) / error(48, o, 6)) > 5.5

    # With walls: the summation-by-parts wall rows are of order 2 (order 4),
    # from the dual complex with the natural data of the scheme.
    def walled_error(N, o):
        t1 = dl.StagTopology((N,), boundary=dl.Boundary.GHOSTED)
        g1 = dl.AnalyticGeometry(t1, lambda xi: xi + 0.04 * np.sin(2 * math.pi * xi))
        V = dl.DiscreteManifold(t1, g1).space(0, o)
        f = lambda x: math.exp(math.sin(2 * math.pi * x))
        x = V.from_function(f, order=12)
        if V.complex == dl.Complex.DUAL:
            x.set_boundary_values(dl.BoundaryRegion.all(), f, order=12, scheme=h)
        s = dl.HodgeStar(V, h)
        y = s(x)
        want = s.range.from_function(f, order=12)
        y -= want
        return y.norm("max") / want.norm("max")

    for o in dl.Orientation:
        assert math.log2(walled_error(32, o) / walled_error(64, o)) > 1.7


def test_collocation_dual_side():
    # The metric on the dual side of every pair: sparse_from = DUAL.
    def dual(order=4, variant=dl.CollocationVariant.CROSS_PAIRED):
        h = dl.HodgeOptions.collocation(order, variant)
        h.sparse_from = (dl.Complex.DUAL,) * 4
        h.inverse_rtol = 1e-14
        return h

    m, jac = _perturbed()
    for boundary, N in ((dl.Boundary.PERIODIC, 8), (dl.Boundary.GHOSTED, 10)):
        topo = dl.StagTopology((N, N), boundary=boundary)
        M = dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, m, jacobian=jac))
        for k in range(3):
            Vd = M.space(k, dl.Orientation.TWISTED)  # dual-hosted: the side with the metric
            assert Vd.complex == dl.Complex.DUAL
            x = random_form(Vd)
            for v in dl.CollocationVariant:
                s = dl.HodgeStar(Vd, dual(4, v))
                assert s.is_sparse == (v == dl.CollocationVariant.MASS)
                y = dl.HodgeStar(s.range, dual(4, v))(s(x))
                y.axpy(-(-1) ** (k * (2 - k)), x)
                assert y.norm("max") < 1e-9
            # The cross pairing turns the star into the dual mass matrix: symmetric, positive.
            h = dual()
            s = dl.HodgeStar(Vd, h)
            P = dl.CrossPairing(Vd, h)
            T = dl.TopologicalPairing(Vd)
            b = random_form(Vd, 3)
            ab, ba = P(x, s(b)), P(b, s(x))
            assert ab == pytest.approx(ba, rel=1e-9, abs=1e-12)
            assert ab == pytest.approx(T(x, s.mass()(b)), rel=1e-9, abs=1e-12)
            assert P(x, s(x)) > 0
            assert dl.InnerProduct(Vd, h)(x, b) == pytest.approx(ab, rel=1e-9, abs=1e-12)
    # The other metric stencils and a full tensor material on the dual side:
    # star star = -1 on 2D 1-forms, symmetric and positive in the cross pairing.
    Vd = M.space(1, dl.Orientation.TWISTED)
    tensor = dl.Material.from_function(M.geometry, lambda x, y: (2.0, 0.3, 1.0 + 0.2 * math.sin(2 * math.pi * x)),
                                       components=3)
    x, b = random_form(Vd, 4), random_form(Vd, 5)
    for st in dl.MetricStencil:
        for w in (None, tensor):
            h = dual()
            h.metric_stencil = st
            s = dl.HodgeStar(Vd, h, w) if w is not None else dl.HodgeStar(Vd, h)
            # The other direction inverts the star of the reciprocal material.
            back = dl.HodgeStar(s.range, h, w.reciprocal()) if w is not None else dl.HodgeStar(s.range, h)
            y = back(s(x))
            y += x
            assert y.norm("max") < 1e-9 * x.norm("max")
            P = dl.CrossPairing(Vd, h)
            assert P(x, s(b)) == pytest.approx(P(b, s(x)), rel=1e-9, abs=1e-12)
            assert P(x, s(x)) > 0

    # The two sides approximate the same star: on 2D 1-forms (cross terms)
    # their difference on a smooth form converges at the order.
    def gap(N):
        t = dl.StagTopology((N, N), boundary=dl.Boundary.PERIODIC)
        V = dl.DiscreteManifold(t, dl.AnalyticGeometry(t, m, jacobian=jac)).space(1, dl.Orientation.STRAIGHT)
        x = V.from_function(lambda u, v: (math.sin(2 * math.pi * u) * math.cos(2 * math.pi * v),
                                          math.cos(2 * math.pi * (u + v))), order=8,
                            kind=dl.FieldKind.ONE_FORM)
        p = dl.HodgeOptions.collocation(4)
        p.inverse_rtol = 1e-14
        a, b = dl.HodgeStar(V, dual())(x), dl.HodgeStar(V, p)(x)
        a -= b
        return a.norm("max") / b.norm("max")

    assert math.log2(gap(16) / gap(32)) > 3.4


def test_collocation_dual_side_maxwell_eigenvalues():
    # Maxwell on the periodic 2D map with H = star B (primal side) and
    # E = star~ D (dual side), both explicit: E'' = -A E with
    # A = -star~ d~ star d (dD/dt = -d~ H in 2D keeps the energy in the cross
    # pairing). The nonzero eigenvalues of A approach those of the flat torus,
    # 4 pi^2 (1, 1, 1, 1, 2, 2, 2, 2), at the order. The grid lives on one
    # rank (dense matrices).
    m, jac = _perturbed()

    def errors(order, N):
        topo = serial_topology((N, N), boundary=dl.Boundary.PERIODIC, stencil_width=order // 2 - 1)
        M = dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, m, jacobian=jac))
        h = dl.HodgeOptions.collocation(order)
        h.sparse_from = (None, dl.Complex.DUAL, None)
        V1 = M.space(1, dl.Orientation.STRAIGHT)
        starE = dl.HodgeStar(V1.dual_space(), h)
        starB = dl.HodgeStar(M.space(2, dl.Orientation.STRAIGHT), h)
        assert not starE.is_sparse and not starB.is_sparse  # explicit, no solve
        d, dt = dl.ExteriorDerivative(V1), dl.ExteriorDerivative(starB.range)
        n = V1.zeros().vec.getSize()
        A = np.empty((n, n))
        e = V1.zeros()
        for j in range(n):
            e.vec.set(0.0)
            e.vec.setValue(j, 1.0)
            e.vec.assemble()
            A[:, j] = -starE(dt(starB(d(e)))).vec.getArray()
        lam = np.linalg.eigvals(A)
        assert np.abs(lam.imag).max() < 1e-8 * np.abs(lam).max()
        lam = np.sort(lam.real)
        assert lam.min() > -1e-8 * lam.max()
        lam = lam[lam > 1e-6 * lam.max()][:8] / (4 * math.pi**2)
        return np.abs(lam - np.array([1, 1, 1, 1, 2, 2, 2, 2])).max()

    for order, N in ((4, 8), (6, 12)):
        coarse, fine = errors(order, N), errors(order, 2 * N)
        assert math.log2(coarse / fine) > order - 0.7


def test_collocation_boundary_star():
    # The collocation boundary star: equal to the SBP one on a rectilinear grid, sparse,
    # symmetric and positive on a non-orthogonal map with walls, star star = +-1.
    topo = dl.StagTopology((12, 10), boundary=dl.Boundary.GHOSTED, stencil_width=3)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    for k in range(2):
        B = M.boundary_space(k, dl.Orientation.STRAIGHT)
        A = dl.BoundaryHodgeStar(B, dl.HodgeOptions.collocation(4)).assemble()
        S = dl.BoundaryHodgeStar(B, dl.HodgeOptions.high_order(4, dl.HighOrderVariant.SBP)).assemble()
        A.axpy(-1.0, S)
        assert A.norm() < 1e-12 * S.norm()

    def bent(xi):
        return np.stack([xi[:, 0] + 0.08 * np.sin(np.pi * xi[:, 1]), xi[:, 1] + 0.12 * np.sin(np.pi * xi[:, 0])], axis=1)

    W = dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, bent))
    for st in dl.MetricStencil:
        h = dl.HodgeOptions.collocation(4, stencil=st)
        for k in range(2):
            B = W.boundary_space(k, dl.Orientation.STRAIGHT)
            S = dl.BoundaryHodgeStar(B, h)
            assert not S.is_diagonal
            A = S.assemble()
            assert (A - A.transpose()).norm() < 1e-12 * A.norm()
            x = random_form(B, 5)
            assert dl.BoundaryTopologicalPairing(B)(x, S(x)) > 0
            y = dl.BoundaryHodgeStar(S.range, h)(S(x))
            y.axpy(-(-1) ** (k * (1 - k)), x)
            assert y.norm("max") < 1e-8


def test_collocation_maxwell_eigenvalues():
    # d^T M_2 d u = lambda M_1 u on the skewed periodic map of the unit torus:
    # N^2 + 1 zero eigenvalues (gradients and the two harmonic forms), then
    # the fourfold 4 pi^2, at the order of the star.
    m, jac = _perturbed()

    def error(N, order):
        topo = dl.StagTopology((N, N), boundary=dl.Boundary.PERIODIC, stencil_width=order // 2 - 1)
        M = dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, m, jacobian=jac))
        h = dl.HodgeOptions.collocation(order, dl.CollocationVariant.MASS)
        V1 = M.space(1, dl.Orientation.STRAIGHT)
        d = dl.ExteriorDerivative(V1)

        def spd(op):  # the mass matrix of a star: its rows without the pairing signs
            A = dense(op.assemble())
            return np.sign(np.diag(A))[:, None] * A

        D, M1, M2 = dense(d.assemble()), spd(dl.HodgeStar(V1, h)), spd(dl.HodgeStar(d.range, h))
        assert np.abs(M1 - M1.T).max() < 1e-13 and np.abs(M2 - M2.T).max() < 1e-13
        L = np.linalg.cholesky(M1)
        Li = np.linalg.inv(L)
        lam = np.linalg.eigvalsh(Li @ (D.T @ M2 @ D) @ Li.T)
        assert np.abs(lam[: N * N + 1]).max() < 1e-8
        return np.abs(lam[N * N + 1: N * N + 5] - 4 * math.pi**2).max() / (4 * math.pi**2)

    assert math.log2(error(8, 4) / error(16, 4)) > 3.5
    assert math.log2(error(10, 6) / error(20, 6)) > 5.3


def test_metric_averaged_mixed_side_maxwell():
    # Maxwell in the unit square with perfectly conducting walls on a map
    # that keeps them, the pair of primal 1-cells with the metric on the dual
    # side (E = star~ D, sparse from D) and the pair of 2-cells on the primal
    # side (H = star B). With D removed on the dual cells of the wall edges
    # (and E = 0 there) the interior blocks give a generalized symmetric
    # eigenproblem: K = d~ star d with the row signs of star~, and star~ itself
    # with those signs is the SPD energy matrix. The nonzero eigenvalues of
    # -K against it approach the cavity's pi^2 (m^2 + n^2).
    m, jac = _perturbed()
    h = dl.HodgeOptions.metric_averaged()
    h.sparse_from = (None, dl.Complex.DUAL, None, None)

    def dense(A):  # the whole matrix on every rank
        rows, cols = A.getSize()
        isr = PETSc.IS().createStride(rows, 0, 1, comm=PETSc.COMM_SELF)
        isc = PETSc.IS().createStride(cols, 0, 1, comm=PETSc.COMM_SELF)
        (sub,) = A.createSubMatrices(isr, iscols=isc)
        return np.array(sub.getValues(range(rows), range(cols)))

    def errors(N):
        topo = dl.StagTopology((N, N), boundary=dl.Boundary.GHOSTED)
        M = dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, m, jacobian=jac))
        V1 = M.space(1, dl.Orientation.STRAIGHT)
        sE = dl.HodgeStar(V1.dual_space(), h)  # D -> E, sparse
        sB = dl.HodgeStar(M.space(2, dl.Orientation.STRAIGHT), h)  # B -> H, sparse
        assert sE.is_sparse and sB.is_sparse
        d = dense(dl.ExteriorDerivative(V1).assemble())
        dt = dense(dl.ExteriorDerivative(sB.range).assemble())
        wall = set(V1.boundary_indices(dl.BoundaryRegion.all()).allGather().getIndices())
        inner = [i for i in range(d.shape[1]) if i not in wall]
        SE = dense(sE.assemble())[np.ix_(inner, inner)]
        sg = np.sign(np.diag(SE))
        A = sg[:, None] * SE
        K = dt[inner, :] @ dense(sB.assemble()) @ d[:, inner] * sg[None, :]
        assert np.abs(A - A.T).max() < 1e-12 * np.abs(A).max()
        assert np.abs(K - K.T).max() < 1e-12 * np.abs(K).max()
        L = np.linalg.cholesky(A)
        lam = np.linalg.eigvalsh(-L.T @ K @ L)  # -K: the curl curl operator, semidefinite
        assert lam.min() > -1e-8 * lam.max()
        lam = lam[lam > 1e-6][:5] / math.pi**2
        return np.abs(lam - np.array([1.0, 1.0, 2.0, 4.0, 4.0]))

    coarse, fine = errors(8), errors(16)  # measured max 0.18 and 0.038 (the 4 pi^2 pair)
    assert fine.max() < 5e-2 and math.log2(coarse.max() / fine.max()) > 1.5


def test_curvilinear_interior_product():
    # A uniform velocity and 1-form on a sheared periodic grid: the extrusion
    # runs on the reference grid (J^{-1} X, flux / det J) and is exact.
    A = np.array([[1.0, 0.3], [0.1, 0.9]])
    topo = dl.StagTopology((6, 6), boundary=dl.Boundary.PERIODIC, stencil_width=3)
    geom = dl.AnalyticGeometry(topo, lambda xi: xi @ A.T, jacobian=lambda xi: np.repeat(A[None], xi.shape[0], axis=0))
    M = dl.DiscreteManifold(topo, geom)
    ref = geom.reference_geometry
    assert isinstance(ref, dl.RectilinearGeometry) and ref.lengths == pytest.approx((1.0, 1.0))
    u = (0.7, -0.4)
    V = M.space(1, dl.Orientation.STRAIGHT)
    a = V.from_function(lambda x, y: (1.0, 0.5), kind=dl.FieldKind.ONE_FORM)
    want = 0.7 * 1.0 - 0.4 * 0.5
    flux = M.space(1, dl.Orientation.TWISTED).from_vector_field(lambda x, y: u, kind=dl.FieldKind.N_MINUS_ONE_FORM)
    vec = M.space(0, dl.Orientation.STRAIGHT, dl.Bundle.tangent(2)).from_vector_field(lambda x, y: u)
    for X in (flux, vec):
        for r in (dl.Reconstruction.CENTERED, dl.Reconstruction.WENO5):
            out = dl.InteriorProduct(X.space, V, dl.ExtrusionScheme(r))(X, a)
            assert out.vec.array == pytest.approx(want, abs=1e-12)


def test_grid_jacobian():
    # Analytic maps: the Jacobian itself. The degree-1 interpolant: sixth-order
    # differences of the map, which at the vertices see the smooth map.
    m, jac = _perturbed(0.1)
    topo = dl.StagTopology((16, 16), boundary=dl.Boundary.PERIODIC)
    ga = dl.AnalyticGeometry(topo, m, jacobian=jac)
    xi = np.array([[0.1, 0.7], [0.45, 0.2]])
    assert np.array_equal(ga.grid_jacobian(xi), ga.jacobian(xi))
    errors = []
    for N in (16, 32):
        topo = dl.StagTopology((N, N), boundary=dl.Boundary.PERIODIC)
        g1 = dl.PolynomialGeometry(topo, map=m, degree=1)
        v = np.stack(np.meshgrid(np.arange(N) / N, np.arange(N) / N), axis=-1).reshape(-1, 2)
        errors.append(np.abs(g1.grid_jacobian(v) - jac(v)).max())
    assert np.log2(errors[0] / errors[1]) > 4.5


def test_indicator_space():
    # On a vertex grid the default reads the physical densities, on an analytic map the reference ones.
    assert dl.ExtrusionScheme(dl.Reconstruction.WENO5).indicators == dl.IndicatorSpace.AUTO
    assert dl.ExtrusionScheme(dl.Reconstruction.WENO5, indicators=dl.IndicatorSpace.PHYSICAL,
                              stencil=dl.ExtrusionStencil.BLOCK).name == \
        "extrusion-weno5-block-physical-indicators"
    m, jac = _perturbed(0.1)
    topo = dl.StagTopology((12, 12), boundary=dl.Boundary.PERIODIC, stencil_width=3)

    def run(M, ind):
        X = M.space(1, dl.Orientation.TWISTED).from_vector_field(
            lambda x, y: [1.0 + 0.3 * math.sin(2 * math.pi * y), 0.5], kind=dl.FieldKind.N_MINUS_ONE_FORM)
        V = M.space(2, dl.Orientation.TWISTED)
        a = V.from_function(lambda x, y: math.exp(math.sin(2 * math.pi * x) * math.cos(2 * math.pi * y)), order=4)
        s = dl.ExtrusionScheme(dl.Reconstruction.WENO5, indicators=ind)
        return dl.InteriorProduct(X.space, V, s)(X, a)

    def diff(a, b):
        d = a.copy()
        d -= b
        return d.norm("max") / b.norm("max")

    for geom, same, other in ((dl.PolynomialGeometry(topo, map=m, degree=1), dl.IndicatorSpace.PHYSICAL,
                               dl.IndicatorSpace.REFERENCE),
                              (dl.AnalyticGeometry(topo, m, jacobian=jac), dl.IndicatorSpace.REFERENCE,
                               dl.IndicatorSpace.PHYSICAL)):
        M = dl.DiscreteManifold(topo, geom)
        auto = run(M, dl.IndicatorSpace.AUTO)
        assert diff(auto, run(M, same)) < 1e-14
        assert diff(auto, run(M, other)) > 1e-12


def test_curvilinear_velocity_gradient():
    # Affine X = B x on a sheared grid with walls: reference differences of
    # the Piola proxy and the chain rule with J^{-1} give B on every cell.
    A = np.array([[1.0, 0.3], [0.1, 0.9]])
    B = np.array([[0.1, -0.7], [0.5, -0.3]])
    topo = dl.StagTopology((6, 6), boundary=dl.Boundary.GHOSTED)
    geom = dl.AnalyticGeometry(topo, lambda xi: xi @ A.T, jacobian=lambda xi: np.repeat(A[None], xi.shape[0], axis=0))
    M = dl.DiscreteManifold(topo, geom)
    XS = M.space(0, dl.Orientation.STRAIGHT, dl.Bundle.tangent(2))
    X = XS.from_vector_field(lambda x, y: (B[0, 0] * x + B[0, 1] * y, B[1, 0] * x + B[1, 1] * y))
    g = dl.VelocityGradient(XS, M.space(0, dl.Orientation.STRAIGHT))(X)
    assert g.vec.array.reshape(-1, 4) == pytest.approx(np.tile(B.ravel(), (g.vec.array.size // 4, 1)), abs=1e-10)


def test_galerkin_hodge_star():
    m, jac = _perturbed()
    topo = dl.StagTopology((5, 4), boundary=dl.Boundary.PERIODIC)
    M = dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, m, jacobian=jac))
    h = dl.HodgeOptions.galerkin()
    assert h.scheme == dl.HodgeScheme.GALERKIN
    for o in dl.Orientation:
        for k in range(3):
            s = dl.HodgeStar(M.space(k, o), h)
            s2 = dl.HodgeStar(s.range, h)
            x = random_form(s.domain)
            y = s2(s(x))
            y.axpy(-(-1) ** (k * (2 - k)), x)
            assert y.norm("max") < 1e-9
    # The primal-sourced direction assembles; the inverse is a solve.
    s = dl.HodgeStar(M.space(1, dl.Orientation.STRAIGHT), h)
    assert s.assemble().getSize()[0] == s.range.global_size
    with pytest.raises(TypeError):
        dl.HodgeStar(s.range, h).assemble()
    # The codifferential is the adjoint of d in the Galerkin inner products.
    for k in range(2):
        V, W = M.space(k, dl.Orientation.STRAIGHT), M.space(k + 1, dl.Orientation.STRAIGHT)
        a, b = random_form(V, 1), random_form(W, 2)
        lhs = dl.InnerProduct(W, h)(dl.ExteriorDerivative(V)(a), b)
        rhs = dl.InnerProduct(V, h)(a, dl.codifferential(W, h)(b))
        assert lhs == pytest.approx(rhs, rel=1e-8, abs=1e-8)
    # Whitney 0-forms sum to one: the star of the constant 1 sums to the area
    # of the polar sector, with any number of Gauss points.
    tb = dl.StagTopology((4, 6), boundary=dl.Boundary.GHOSTED)
    polar = dl.AnalyticGeometry(
        tb, lambda xi: np.stack([xi[:, 0] * np.cos(xi[:, 1]), xi[:, 0] * np.sin(xi[:, 1])], axis=1),
        lengths=(1.0, math.pi / 2), origin=(1.0, 0.0))
    P = dl.DiscreteManifold(tb, polar)
    for q in (0, 3):
        star = dl.HodgeStar(P.space(0, dl.Orientation.STRAIGHT), dl.HodgeOptions.galerkin(q))
        ones = star.domain.zeros()
        ones.vec.set(1.0)
        assert star(ones).vec.sum() == pytest.approx(3 * math.pi / 4, rel=1e-6)
    # Materials: a constant scales the star, also in the inverse direction.
    c = dl.Material.constant(P.geometry, 2.5)
    for o in dl.Orientation:
        V = P.space(0, o)
        x = random_form(V)
        y = dl.HodgeStar(V, h, c)(x)
        y.axpy(-2.5, dl.HodgeStar(V, h)(x))
        assert y.norm("max") < 1e-9
    tensor = dl.Material.from_cells(P.geometry, lambda x, y: (1.0, 2.0), components=2)
    with pytest.raises(TypeError):
        dl.HodgeStar(P.space(0, dl.Orientation.STRAIGHT), h, tensor)


def test_orthogonal_maps():
    # Materials with the diagonal star on an orthogonal map: a diagonal tensor acts along the grid
    # lines, so the rotated and scaled box gives the star of the rectilinear box [0, 1.3] x [0, 0.7].
    t = 0.6
    Q = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    S = np.diag([1.3, 0.7])
    topo = dl.StagTopology((6, 5), boundary=dl.Boundary.GHOSTED)
    X = dl.DiscreteManifold(topo, dl.AnalyticGeometry(
        topo, lambda xi: xi @ (Q @ S).T, jacobian=lambda xi: np.repeat((Q @ S)[None], xi.shape[0], axis=0),
        orthogonal=True))
    R = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo, lengths=(1.3, 0.7)))

    def k(y0, y1):
        return (1.5 + 0.3 * math.sin(4 * y0), 0.8 + 0.2 * math.cos(3 * y1))

    def kx(x, y):
        y0, y1 = Q.T @ np.array([x, y])
        return k(y0, y1)

    wr = dl.Material.from_function(R.geometry, k, components=2)
    wx = dl.Material.from_function(X.geometry, kx, components=2)
    sr = dl.HodgeStar(R.space(1, dl.Orientation.STRAIGHT), dl.HodgeScheme.DIAGONAL, wr)
    sx = dl.HodgeStar(X.space(1, dl.Orientation.STRAIGHT), dl.HodgeScheme.DIAGONAL, wx)
    a = random_form(sr.domain)
    ax = sx.domain.zeros()
    ax.vec.setArray(a.vec.getArray())
    yr, yx = sr(a), sx(ax)
    assert np.max(np.abs(yx.vec.getArray() - yr.vec.getArray())) < 1e-10 * yr.norm("max")
    # Separable maps: exact measures, vertex planes, the diagonal star with a material.
    sep = dl.AnalyticGeometry.separable(topo, [lambda s: s + 0.1 * math.sin(2 * math.pi * s), lambda s: 2 * s])
    assert sep.is_separable and sep.is_orthogonal
    assert sep.vertex_planes(1) == pytest.approx(np.linspace(0.0, 2.0, 6))
    star = dl.HodgeStar(dl.DiscreteManifold(topo, sep).space(0, dl.Orientation.STRAIGHT), dl.HodgeScheme.DIAGONAL,
                        dl.Material.constant(sep, 3.0))
    ones = star.domain.zeros()
    ones.vec.set(1.0)
    assert star(ones).vec.sum() == pytest.approx(6.0, rel=1e-12)
    assert not X.geometry.is_separable
    with pytest.raises(ValueError):
        X.geometry.vertex_planes(0)
    with pytest.raises(RuntimeError):
        dl.AnalyticGeometry.separable(topo, [lambda s: -s, lambda s: s])
    # CG interpolants are never orthogonal.
    with pytest.raises(TypeError):
        dl.PolynomialGeometry(topo, map=lambda xi: xi, orthogonal=True)


def test_sbp_on_orthogonal_maps():
    # The SBP star on an orthogonal map: on the rotated and scaled box (constant Lame coefficients
    # 1.3 and 0.7) it is the star of the rectilinear box [0, 1.3] x [0, 0.7], the boundary star
    # and star_reduction too; Pam needs a rectilinear geometry, SBP an orthogonal map.
    t = 0.6
    Q = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    S = np.diag([1.3, 0.7])
    topo = dl.StagTopology((12, 10), boundary=dl.Boundary.GHOSTED, stencil_width=3)
    X = dl.DiscreteManifold(topo, dl.AnalyticGeometry(
        topo, lambda xi: xi @ (Q @ S).T, jacobian=lambda xi: np.repeat((Q @ S)[None], xi.shape[0], axis=0),
        orthogonal=True))
    R = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo, lengths=(1.3, 0.7)))
    h = dl.HodgeOptions.high_order(4, dl.HighOrderVariant.SBP)

    def same(fx, fr, tol):
        assert np.max(np.abs(fx.vec.getArray() - fr.vec.getArray())) < tol * (1 + fr.norm("max"))

    for k in range(3):
        sr = dl.HodgeStar(R.space(k, dl.Orientation.STRAIGHT), h)
        sx = dl.HodgeStar(X.space(k, dl.Orientation.STRAIGHT), h)
        assert sx.is_sparse
        a = random_form(sr.domain)
        ax = sx.domain.zeros()
        ax.vec.setArray(a.vec.getArray())
        same(sx(ax), sr(a), 1e-12)
    for k in range(2):
        br = dl.BoundaryHodgeStar(R.space(k, dl.Orientation.STRAIGHT).boundary_space(), h)
        bx = dl.BoundaryHodgeStar(X.space(k, dl.Orientation.STRAIGHT).boundary_space(), h)
        a = random_form(br.domain)
        ax = bx.domain.zeros()
        ax.vec.setArray(a.vec.getArray())
        same(bx(ax), br(a), 1e-12)
    # star_reduction of the dual 0-forms of the twisted mapping: the field in rotated coordinates.
    Xt = dl.DiscreteManifold(topo, X.geometry, dl.GridMapping.twisted_on_primal())
    Rt = dl.DiscreteManifold(topo, R.geometry, dl.GridMapping.twisted_on_primal())

    def f_box(x, y):
        return math.exp(0.3 * x) * math.cos(0.7 * y)

    def f_rot(x, y):
        y0, y1 = Q.T @ np.array([x, y])
        return f_box(y0, y1)

    rx = dl.star_reduction(Xt.space(0, dl.Orientation.STRAIGHT), f_rot, h)
    rr = dl.star_reduction(Rt.space(0, dl.Orientation.STRAIGHT), f_box, h)
    same(rx, rr, 1e-12)
    with pytest.raises(TypeError):
        dl.HodgeStar(X.space(1, dl.Orientation.STRAIGHT), dl.HodgeOptions.high_order(4, dl.HighOrderVariant.PAM))
    m, jac = _perturbed()
    W = dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, m, jacobian=jac))
    with pytest.raises(TypeError):
        dl.HodgeStar(W.space(1, dl.Orientation.STRAIGHT), h)


def test_analytic_geometry_checkpoint(tmp_path):
    topo = dl.StagTopology((5, 4), boundary=(dl.Boundary.PERIODIC, dl.Boundary.GHOSTED))
    m, jac = _perturbed()
    M = dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, m))
    u = M.space(0, dl.Orientation.STRAIGHT).from_function(lambda x, y: x * y)
    path = tmp_path / "analytic.h5"
    with dl.CheckpointFile(path, "w") as f:
        f.save(M, "mesh")
        f.save(u, "u")
    with dl.CheckpointFile(path) as f:
        # Without its map the mesh comes back as the degree-2 interpolant of its coordinates.
        P = f.load_manifold("mesh")
        assert isinstance(P.geometry, dl.PolynomialGeometry) and P.geometry.degree == 2
        xi = np.array([[0.13, 0.4], [0.75, 0.9]])
        assert P.geometry.map(xi) == pytest.approx(m(xi), abs=1e-3)
        with pytest.raises(TypeError):
            f.load_manifold("mesh", jacobian=jac)
        with pytest.raises(RuntimeError):
            f.load_manifold("mesh", map=_perturbed(0.02)[0])
        M2 = f.load_manifold("mesh", map=m, jacobian=jac)
        assert isinstance(M2.geometry, dl.AnalyticGeometry) and M2.geometry.checkpoint_degree == 2
        v = f.load(M2.space(0, dl.Orientation.STRAIGHT), "u")
        assert v.vec.getArray() == pytest.approx(u.vec.getArray())
    # A higher checkpoint degree stores the nodes of that interpolant too: the mesh comes back
    # without its map as the polynomial geometry of that degree, much closer to the map.
    with pytest.raises(RuntimeError):
        dl.AnalyticGeometry(topo, m, checkpoint_degree=6)
    M5 = dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, m, checkpoint_degree=5))
    assert M5.geometry.checkpoint_degree == 5
    path5 = tmp_path / "analytic5.h5"
    with dl.CheckpointFile(path5, "w") as f:
        f.save(M5, "mesh")
    with dl.CheckpointFile(path5) as f:
        P5 = f.load_manifold("mesh")
        assert isinstance(P5.geometry, dl.PolynomialGeometry) and P5.geometry.degree == 5
        assert P5.geometry.map(xi) == pytest.approx(m(xi), abs=1e-6)
        assert f.load_manifold("mesh", map=m).geometry.checkpoint_degree == 5
    from declib.post import load_mesh
    mesh = load_mesh(path5, "mesh")
    assert mesh.geometry == "analytic" and mesh.degree == 5
    assert mesh.map(xi) == pytest.approx(m(xi), abs=1e-6)


def _annulus(xi):
    r, t = xi[:, 0], xi[:, 1]
    return np.stack([r * np.cos(t), r * np.sin(t)], axis=1)


def _annulus_manifold(degree=3, cells=(4, 12), placement=dl.DualPlacement.REFERENCE_CENTRE):
    topo = dl.StagTopology(cells, boundary=(dl.Boundary.GHOSTED, dl.Boundary.PERIODIC))
    geom = dl.PolynomialGeometry(topo, map=_annulus, degree=degree, lengths=(1.0, 2 * math.pi),
                                 origin=(1.0, 0.0), dual_placement=placement)
    return dl.DiscreteManifold(topo, geom)


def test_polynomial_geometry(tmp_path):
    # Degree 3 reproduces a cubic map; nodes sit at the reference node positions.
    topo = dl.StagTopology((4, 5), boundary=(dl.Boundary.PERIODIC, dl.Boundary.GHOSTED))

    def cubic(xi):
        return np.stack([xi[:, 0] + 0.05 * xi[:, 1] ** 3, xi[:, 1] + 0.1 * xi[:, 1] ** 2], axis=1)

    geom = dl.PolynomialGeometry(topo, map=cubic, degree=3)
    assert geom.degree == 3 and geom.nodes.shape == (13, 16, 2)
    rx, ry = dl.PolynomialGeometry.reference_nodes(topo, 3)
    X, Y = np.meshgrid(rx, ry, indexing="ij")
    assert geom.nodes.reshape(-1, 2) == pytest.approx(cubic(np.stack([X.ravel(), Y.ravel()], axis=1)))
    xi = np.array([[0.13, 0.41], [0.92, 0.07], [0.5, 0.99]])
    assert geom.map(xi) == pytest.approx(cubic(xi))
    # The same geometry from its nodes, and a vertex grid (degree 1).
    again = dl.PolynomialGeometry(topo, nodes=geom.nodes, degree=3)
    assert again.map(xi) == pytest.approx(geom.map(xi))
    vx, vy = dl.PolynomialGeometry.reference_nodes(topo, 1)
    V = np.stack(np.meshgrid(vx, vy, indexing="ij"), axis=-1)
    V[..., 0] += 0.02 * np.sin(2 * np.pi * V[..., 1])
    vg = dl.VertexGeometry(topo, V)
    assert isinstance(vg, dl.PolynomialGeometry) and vg.degree == 1
    with pytest.raises(ValueError):
        dl.PolynomialGeometry(topo)
    with pytest.raises(RuntimeError):
        dl.PolynomialGeometry(topo, map=cubic, degree=6)
    # Degrees 4 and 5 (Gauss-Lobatto nodes) reproduce quartic and quintic maps.
    for deg in (4, 5):
        def poly(xi, deg=deg):
            t = xi[:, 1]
            return np.stack([xi[:, 0] + 0.05 * t**deg, t + 0.02 * t ** (deg - 1) * (1 - t)], axis=1)

        g = dl.PolynomialGeometry(topo, map=poly, degree=deg)
        assert g.degree == deg and g.nodes.shape == (4 * deg + 1, 5 * deg + 1, 2)
        assert g.map(xi) == pytest.approx(poly(xi), abs=1e-13)
    # Stokes for the de Rham maps on the annulus, across the periodic seam, for both placements.
    for placement in (dl.DualPlacement.REFERENCE_CENTRE, dl.DualPlacement.BARYCENTRIC):
        M = _annulus_manifold(placement=placement)
        assert M.geometry.dual_placement == placement
        assert M.geometry.period_shift(1) == pytest.approx((0.0, 0.0), abs=1e-12)
        d = dl.ExteriorDerivative(M.space(0, dl.Orientation.STRAIGHT))
        u = d.domain.from_function(lambda x, y: x * x * y, order=8)
        du = d.range.from_vector_field(lambda x, y: (2 * x * y, x * x), kind=dl.FieldKind.ONE_FORM, order=8)
        err = d(u)
        err -= du
        assert err.vec.norm(PETSc.NormType.INFINITY) < 1e-9
    # Checkpoints keep the nodes and the placement.
    M = _annulus_manifold(degree=2, placement=dl.DualPlacement.BARYCENTRIC)
    path = tmp_path / "polynomial.h5"
    with dl.CheckpointFile(path, "w") as f:
        f.save(M, "mesh")
    with dl.CheckpointFile(path) as f:
        assert f.mesh_geometry("mesh") == "polynomial"
        with pytest.raises(TypeError):
            f.load_manifold("mesh", map=_annulus)
        M2 = f.load_manifold("mesh")
    assert isinstance(M2.geometry, dl.PolynomialGeometry) and M2.geometry.degree == 2
    assert M2.geometry.dual_placement == dl.DualPlacement.BARYCENTRIC
    assert M2.geometry.nodes == pytest.approx(M.geometry.nodes)


def test_piola_proxy():
    # A constant field on an affine grid: the proxies give it back exactly at every target.
    topo = dl.StagTopology((5, 4), boundary=dl.Boundary.GHOSTED)
    A = np.array([[1.2, 0.3], [-0.2, 0.9]])
    M = dl.DiscreteManifold(topo, dl.PolynomialGeometry(topo, map=lambda xi: xi @ A.T, degree=1))
    c = (0.7, -0.4)
    one = M.space(1, dl.Orientation.STRAIGHT).from_vector_field(lambda x, y: c, kind=dl.FieldKind.ONE_FORM)
    flux = M.space(1, dl.Orientation.TWISTED).from_vector_field(lambda x, y: c,
                                                                 kind=dl.FieldKind.N_MINUS_ONE_FORM)
    for form, kind in ((one, dl.FieldKind.ONE_FORM), (flux, dl.FieldKind.N_MINUS_ONE_FORM)):
        for at in (dl.ProxyLocation.CELLS, dl.ProxyLocation.VERTICES):
            p = dl.reconstruct_proxy(form, kind, at).vec.getArray().reshape(-1, 2)
            assert p == pytest.approx(np.tile(c, (len(p), 1)), abs=1e-10)


def test_post_mapped_meshes(tmp_path):
    pytest.importorskip("h5py")
    from declib import post
    from declib.post import cells as C

    M = _annulus_manifold(degree=3)
    geom = M.geometry
    u = M.space(0, dl.Orientation.STRAIGHT).from_function(lambda x, y: x * x * y, order=8)
    du = dl.ExteriorDerivative(u.space)(u)
    path = tmp_path / "annulus.h5"
    with dl.CheckpointFile(path, "w") as f:
        f.save(M, "mesh")
        f.save(u, "u")
        f.save(du, "du")
    mesh = post.load_mesh(path, "mesh")
    live = post.MeshData.from_manifold(M)
    assert mesh.mapped and mesh.geometry == "polynomial" and mesh.degree == 3
    assert mesh.nodes == pytest.approx(geom.nodes) and live.nodes == pytest.approx(geom.nodes)
    # The NumPy map and Jacobian are the library's, also across the seam and beyond the walls.
    xi = np.array([[1.3, 0.2], [1.95, 6.1], [1.5, -0.4], [1.1, 7.0], [0.9, 1.0], [2.2, 3.0]])
    assert mesh.map(xi) == pytest.approx(geom.map(xi), abs=1e-12)
    assert mesh.jacobian(xi) == pytest.approx(geom.jacobian(xi), abs=1e-10)
    # Measures: the elements and the dual 2-cells tile the annulus; radial edges have length 1/4.
    area = C.measures(mesh, 0b11, "primal").sum()
    assert area == pytest.approx(3 * math.pi, rel=1e-4)
    assert C.measures(mesh, 0b00, "dual").sum() == pytest.approx(area, rel=1e-12)
    assert C.measures(mesh, 0b01, "primal") == pytest.approx(np.full((4, 12), 0.25))
    # Coordinates are physical; the proxy of du matches the library's ProxyReconstruction.
    data = post.load_form(path, "du")
    x, y = data.coordinates("edge_x")
    assert np.hypot(x, y)[0] == pytest.approx(np.full(12, 1.125), abs=1e-12)
    # The library's proxy goes through a file too, which stores it in natural order on any number of ranks.
    for loc, at in (("cells", dl.ProxyLocation.CELLS), ("vertices", dl.ProxyLocation.VERTICES)):
        (vals,) = post.proxy(data, "one_form", loc).values.values()
        with dl.CheckpointFile(tmp_path / f"proxy_{loc}.h5", "w") as f:
            f.save(M, "mesh")
            f.save(dl.reconstruct_proxy(du, dl.FieldKind.ONE_FORM, at), "proxy")
        (lib,) = post.load_form(tmp_path / f"proxy_{loc}.h5", "proxy").values.values()
        assert lib.shape == vals.shape and vals == pytest.approx(lib, abs=1e-10)
    # An analytic mesh is read through its degree-2 interpolant.
    A = dl.DiscreteManifold(M.topology, dl.AnalyticGeometry(M.topology, _annulus, lengths=(1.0, 2 * math.pi),
                                                            origin=(1.0, 0.0)))
    with dl.CheckpointFile(tmp_path / "analytic.h5", "w") as f:
        f.save(A, "mesh")
    am = post.load_mesh(tmp_path / "analytic.h5", "mesh")
    assert am.geometry == "analytic" and am.degree == 2
    assert am.nodes == pytest.approx(post.MeshData.from_manifold(A).nodes, abs=1e-12)
    assert am.map(xi[:2]) == pytest.approx(_annulus(xi[:2]), abs=5e-3)
    # Plots draw the curved mesh.
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ax = post.plot_scalar_2d(post.load_form(path, "u"))
    assert ax.get_xlim() == pytest.approx((-2.0, 2.0), abs=1e-2)
    post.plot_vector_2d(data, kind="one_form")
    ax = post.plot_mesh(mesh, which="both")
    assert len(ax.collections) > 0
    plt.close("all")


def test_discrete_geometric_hodge_star():
    m, jac = _perturbed()
    topo = dl.StagTopology((5, 4), boundary=dl.Boundary.PERIODIC)
    M = dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, m, jacobian=jac))
    h = dl.HodgeOptions.discrete_geometric()
    assert h.scheme == dl.HodgeScheme.DISCRETE_GEOMETRIC
    for o in dl.Orientation:
        for k in range(3):
            s = dl.HodgeStar(M.space(k, o), h)
            s2 = dl.HodgeStar(s.range, h)
            x = random_form(s.domain)
            y = s2(s(x))
            y.axpy(-(-1) ** (k * (2 - k)), x)
            assert y.norm("max") < 1e-9
    s = dl.HodgeStar(M.space(1, dl.Orientation.STRAIGHT), h)
    assert s.assemble().getSize()[0] == s.range.global_size
    with pytest.raises(TypeError):
        dl.HodgeStar(s.range, h).assemble()
    # Patch test: a uniform 1-form goes to the de Rham map of its star exactly
    # (up to the quadrature of the de Rham maps on the curved cells).
    V = M.space(1, dl.Orientation.STRAIGHT)
    u = V.from_function(lambda x, y: (0.7, -0.4), order=10, kind=dl.FieldKind.ONE_FORM)
    want = s.range.from_function(lambda x, y: (0.7, -0.4), order=10, kind=dl.FieldKind.N_MINUS_ONE_FORM)
    y = s(u)
    y.axpy(-1.0, want)
    assert y.norm("max") < 1e-10 * want.norm("max")
    # The codifferential is the adjoint of d in the discrete geometric inner products.
    for k in range(2):
        V, W = M.space(k, dl.Orientation.STRAIGHT), M.space(k + 1, dl.Orientation.STRAIGHT)
        a, b = random_form(V, 1), random_form(W, 2)
        lhs = dl.InnerProduct(W, h)(dl.ExteriorDerivative(V)(a), b)
        rhs = dl.InnerProduct(V, h)(a, dl.codifferential(W, h)(b))
        assert lhs == pytest.approx(rhs, rel=1e-8, abs=1e-8)


def test_metric_averaged_hodge_star():
    m, jac = _perturbed()
    topo = dl.StagTopology((5, 4), boundary=dl.Boundary.PERIODIC)
    M = dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, m, jacobian=jac))
    h = dl.HodgeOptions.metric_averaged()
    assert h.scheme == dl.HodgeScheme.METRIC_AVERAGED
    for o in dl.Orientation:
        for k in range(3):
            s = dl.HodgeStar(M.space(k, o), h)
            s2 = dl.HodgeStar(s.range, h)
            x = random_form(s.domain)
            y = s2(s(x))
            y.axpy(-(-1) ** (k * (2 - k)), x)
            assert y.norm("max") < 1e-9
    s = dl.HodgeStar(M.space(1, dl.Orientation.STRAIGHT), h)
    assert s.assemble().getSize()[0] == s.range.global_size
    with pytest.raises(TypeError):
        dl.HodgeStar(s.range, h).assemble()
    # On a shear (constant metric) a uniform 1-form goes to the de Rham map of its star exactly.
    A = np.array([[1.0, 0.3], [0.1, 0.9]])
    topo = dl.StagTopology((5, 4), boundary=dl.Boundary.GHOSTED)
    S = dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, lambda xi: xi @ A.T,
                                                      jacobian=lambda xi: np.repeat(A[None], xi.shape[0], axis=0)))
    V = S.space(1, dl.Orientation.STRAIGHT)
    s = dl.HodgeStar(V, h)
    u = V.from_function(lambda x, y: (0.7, -0.4), kind=dl.FieldKind.ONE_FORM)
    want = s.range.from_function(lambda x, y: (0.7, -0.4), kind=dl.FieldKind.N_MINUS_ONE_FORM)
    y = s(u)
    y.axpy(-1.0, want)
    assert y.norm("max") < 1e-11 * want.norm("max")
    # The codifferential is the adjoint of d in the metric-averaged inner products.
    for k in range(2):
        V, W = M.space(k, dl.Orientation.STRAIGHT), M.space(k + 1, dl.Orientation.STRAIGHT)
        a, b = random_form(V, 1), random_form(W, 2)
        lhs = dl.InnerProduct(W, h)(dl.ExteriorDerivative(V)(a), b)
        rhs = dl.InnerProduct(V, h)(a, dl.codifferential(W, h)(b))
        assert lhs == pytest.approx(rhs, rel=1e-8, abs=1e-8)


def test_full_tensor_material():
    # A full symmetric tensor on the reference box gives the star of a sheared box.
    A = np.array([[1.0, 0.3], [0.1, 0.9]])
    det = np.linalg.det(A)
    Ai = np.linalg.inv(A)
    K = det * Ai @ Ai.T  # the 1-form proxy pulled back
    topo = dl.StagTopology((5, 4), boundary=dl.Boundary.GHOSTED)
    R = dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, lambda xi: xi, orthogonal=True))
    X = dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, lambda xi: xi @ A.T,
                                                      jacobian=lambda xi: np.repeat(A[None], xi.shape[0], axis=0)))
    w = dl.Material.from_function(R.geometry, lambda x, y: (K[0, 0], K[0, 1], K[1, 1]), components=3)
    assert w.is_full_tensor and w.components == 3
    assert np.allclose(w.matrix(0.2, 0.3), K)
    assert np.allclose(w.reciprocal().matrix(0.2, 0.3), np.linalg.inv(K))
    for h in (dl.HodgeOptions.galerkin(), dl.HodgeOptions.discrete_geometric(), dl.HodgeOptions.metric_averaged()):
        sx = dl.HodgeStar(X.space(1, dl.Orientation.STRAIGHT), h)
        sr = dl.HodgeStar(R.space(1, dl.Orientation.STRAIGHT), h, w)
        a = random_form(sx.domain)
        ar = sr.domain.zeros()
        ar.vec.setArray(a.vec.getArray())
        yx, yr = sx(a), sr(ar)
        assert np.max(np.abs(yx.vec.getArray() - yr.vec.getArray())) < 1e-10 * yx.norm("max")
    with pytest.raises(TypeError):
        dl.HodgeStar(R.space(1, dl.Orientation.STRAIGHT), dl.HodgeScheme.DIAGONAL, w)
    with pytest.raises(TypeError):
        dl.Material.from_function(R.geometry, lambda x, y: (1.0, 0.0, 1.0, 2.0), components=4)
    # The collocation star, every metric stencil and both variants, on a periodic grid.
    tp = dl.StagTopology((8, 8), boundary=dl.Boundary.PERIODIC)
    R = dl.DiscreteManifold(tp, dl.AnalyticGeometry(tp, lambda xi: xi, orthogonal=True))
    X = dl.DiscreteManifold(tp, dl.AnalyticGeometry(tp, lambda xi: xi @ A.T,
                                                   jacobian=lambda xi: np.repeat(A[None], xi.shape[0], axis=0)))
    w = dl.Material.from_function(R.geometry, lambda x, y: (K[0, 0], K[0, 1], K[1, 1]), components=3)
    for st in dl.MetricStencil:
        for v in dl.CollocationVariant:
            h = dl.HodgeOptions.collocation(4, v, st)
            sx = dl.HodgeStar(X.space(1, dl.Orientation.STRAIGHT), h)
            sr = dl.HodgeStar(R.space(1, dl.Orientation.STRAIGHT), h, w)
            a = random_form(sx.domain)
            ar = sr.domain.zeros()
            ar.vec.setArray(a.vec.getArray())
            yx, yr = sx(a), sr(ar)
            assert np.max(np.abs(yx.vec.getArray() - yr.vec.getArray())) < 1e-10 * yx.norm("max")


def test_mgd_boundary_hodge_star():
    # The MGD boundary star (orders 4 and 6) is symmetric positive definite and inverts with its dual star.
    A = np.array([[1.0, 0.3], [0.1, 0.9]])
    topo = dl.StagTopology((8, 8), boundary=dl.Boundary.GHOSTED)
    M = dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, lambda xi: xi @ A.T,
                                                      jacobian=lambda xi: np.repeat(A[None], xi.shape[0], axis=0)))
    for order in (4, 6):
        h = dl.HodgeOptions.mgd(order)
        for k in range(2):
            B = M.boundary_space(k, dl.Orientation.STRAIGHT)
            S = dl.BoundaryHodgeStar(B, h)
            T = dl.BoundaryHodgeStar(S.range, h)
            a = random_form(B)
            y = T(S(a))
            y.axpy(-1.0, a)
            assert y.norm("max") < 1e-7 * a.norm("max")
            I = dl.BoundaryInnerProduct(B, h)
            b = random_form(B, 3)
            assert I(a, b) == pytest.approx(I(b, a), rel=1e-10)
            assert I(a, a) > 0
    with pytest.raises(TypeError):
        dl.BoundaryHodgeStar(M.boundary_space(0, dl.Orientation.STRAIGHT), dl.HodgeOptions.galerkin(order=8))


def test_natural_load():
    # Stokes' theorem: the load of omega = x dy, paired with 1 and with x, gives the
    # area of the box and the integral of 2 x.
    M = manifold(2, 8, boundary=dl.Boundary.GHOSTED)
    V = M.space(0, dl.Orientation.STRAIGHT)
    omega = lambda x, y: [0.0, x]  # noqa: E731
    one, x = V.from_function(lambda x, y: 1.0), V.from_function(lambda x, y: x)
    everywhere = dl.BoundaryRegion.all()
    for scheme in (dl.HodgeScheme.DIAGONAL, dl.HodgeOptions.mgd(4)):
        load = dl.natural_load(V, everywhere, omega, scheme, dl.FieldKind.ONE_FORM)
        assert load.vec.dot(one.vec) == pytest.approx(1.0, rel=1e-12)
        assert load.vec.dot(x.vec) == pytest.approx(1.0, rel=1e-12)
    high = dl.natural_load(V, dl.BoundaryRegion.face(0, dl.Side.HIGH), omega, kind=dl.FieldKind.ONE_FORM)
    assert high.vec.dot(one.vec) == pytest.approx(1.0, rel=1e-12)
    with pytest.raises(TypeError):
        dl.natural_load(M.space(0, dl.Orientation.TWISTED), everywhere, omega, kind=dl.FieldKind.ONE_FORM)


def test_curved_boundary_hodge_star():
    A = np.array([[1.0, 0.3, -0.2], [0.1, 0.9, 0.25], [-0.15, 0.2, 1.1]])
    topo = dl.StagTopology((4, 4, 4), boundary=dl.Boundary.GHOSTED)
    M = dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, lambda xi: xi @ A.T,
                                                      jacobian=lambda xi: np.repeat(A[None], xi.shape[0], axis=0)))
    with pytest.raises(TypeError):
        dl.BoundaryHodgeStar(M.space(1, dl.Orientation.STRAIGHT))  # the diagonal star needs orthogonal cells
    for scheme in (dl.HodgeScheme.GALERKIN, dl.HodgeScheme.DISCRETE_GEOMETRIC, dl.HodgeScheme.METRIC_AVERAGED):
        for o in dl.Orientation:
            B = M.boundary_space(1, o)
            S = dl.BoundaryHodgeStar(B, dl.HodgeOptions(scheme))
            T = dl.BoundaryHodgeStar(S.range, scheme)
            a = random_form(B)
            y = T(S(a))
            y.axpy(1.0, a)  # star star = (-1)^{1 * 1} on boundary 1-forms in 3D
            assert y.norm("max") < 1e-7 * a.norm("max")
            I = dl.BoundaryInnerProduct(B, scheme)
            b = random_form(B, 3)
            assert I(a, b) == pytest.approx(I(b, a), rel=1e-7)
            assert I(a, a) > 0
