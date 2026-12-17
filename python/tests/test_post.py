"""Tests of declib.post: reading checkpoint files without DecLib++, densities, proxies and norms.

The files are written with the compiled extension; declib.post reads them
with h5py only.
"""

import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import declib as dl

h5py = pytest.importorskip("h5py")
from declib import post  # noqa: E402
from parallel import COMM, RANK  # noqa: E402

pytestmark = pytest.mark.skipif(not dl.CheckpointFile.available(), reason="DecLib++ built without HDF5")

B = dl.Boundary
MAPPINGS = [dl.GridMapping.straight_on_primal(), dl.GridMapping.twisted_on_primal()]
ORIENTATIONS = [dl.Orientation.STRAIGHT, dl.Orientation.TWISTED]
CELLS = (4, 5, 6)
SHIFTED_CELLS = (6, 7, 6)
LENGTHS = (1.0, 2.0, 3.0)
ORIGIN = (0.5, 0.0, -1.0)


def boundaries(n):
    """Periodic, bounded, and mixed (bounded x and z, periodic y)."""
    return [(B.PERIODIC,) * n, (B.GHOSTED,) * n, (B.GHOSTED, B.PERIODIC, B.GHOSTED)[:n]]


def manifold(n, bnd, mapping, layout=None, cells=CELLS):
    topo = dl.StagTopology(cells[:n], boundary=bnd)
    geom = dl.RectilinearGeometry(topo, lengths=LENGTHS[:n], origin=ORIGIN[:n], layout=layout)
    return dl.DiscreteManifold(topo, geom, mapping)


def random_form(space, seed):
    f = space.zeros()
    f.vec.setArray(np.random.default_rng(seed).uniform(-1, 1, space.local_size))
    return f


def save(path, M, **forms):
    with dl.CheckpointFile(path, "w") as f:
        f.save(M, "mesh")
        for name, form in forms.items():
            f.save(form, name)


def edited_copy(path, name, edit):
    """A copy of ``path`` named ``name``, changed by ``edit(h5py.File)`` on rank 0 while the other ranks
    wait. A new name keeps every rank from reading attributes it cached while the original was open."""
    out = path.with_name(name)
    if RANK == 0:
        shutil.copyfile(path, out)
        with h5py.File(out, "a") as h:
            edit(h)
    COMM.barrier()
    return out


def basis(n, k):
    """Axis masks of the basis k-forms dx^I, in the order of FieldKind.COMPONENTS."""
    return [m for m in range(1 << n) if bin(m).count("1") == k]


@pytest.mark.parametrize("mapping", MAPPINGS)
@pytest.mark.parametrize("n", [1, 2, 3])
def test_layout_coordinates_and_densities(tmp_path, n, mapping):
    """A linear form on the primal complex and a constant one on either complex load exactly as expected.

    The mean of a linear function over a box is its value at the centre, so the
    density of a primal-hosted linear form equals the function at
    ``coordinates``; a constant form has density equal to its coefficient on
    every cell, half dual cells included. Together these pin the stratum
    names, the axis order, the trimming and the measures.
    """
    rng = np.random.default_rng(n)
    for bnd in boundaries(n):
        M = manifold(n, bnd, mapping)
        for k in range(n + 1):
            for o in ORIENTATIONS:
                for r in (1, 2):
                    bundle = dl.Bundle.scalar() if r == 1 else dl.Bundle.trivial(2)
                    V = M.space(k, o, bundle)
                    m = math.comb(n, k)
                    c = rng.uniform(-1, 1, (m, r))
                    g = rng.uniform(-1, 1, (m, r, n))
                    const = V.from_function(lambda *x: tuple(c.reshape(-1)), kind=dl.FieldKind.COMPONENTS) \
                        if not (n == 2 and k == 1) else V.from_function(lambda *x: tuple(c.reshape(-1)),
                                                                         kind=dl.FieldKind.ONE_FORM)
                    lin = V.from_function(lambda *x: tuple((c + g @ np.array(x)).reshape(-1)), order=2,
                                          kind=dl.FieldKind.COMPONENTS if not (n == 2 and k == 1)
                                          else dl.FieldKind.ONE_FORM)
                    path = tmp_path / "f.h5"
                    save(path, M, const=const, lin=lin)
                    a = post.load_form(path, "const")
                    assert a.complex == V.complex.value and a.degree == k and a.bundle_rank == r
                    assert a.orientation == o.value and a.times is None and a.num_steps == 1
                    expected_strata = {post.cells.stratum_name(T, n): T for T in
                                       post.cells.storage_strata(n, k, a.complex)}
                    assert set(a.values) == set(expected_strata)
                    da = post.density(a)
                    for s, T in expected_strata.items():
                        shape = tuple(CELLS[ax] if (T >> ax & 1) or bnd[ax] == B.PERIODIC else CELLS[ax] + 1
                                      for ax in range(n))
                        assert a[s].shape == (1,) + shape + (r,)
                        b = basis(n, k).index(post.cells.cell_axes(T, n, a.complex))
                        assert np.allclose(da[s][0], c[b], atol=1e-12)
                    if a.complex == "primal":
                        dl_ = post.density(post.load_form(path, "lin"))
                        for s, T in expected_strata.items():
                            X = np.stack(dl_.coordinates(s), axis=-1)
                            b = basis(n, k).index(T)
                            assert np.allclose(dl_[s][0], c[b] + X @ g[b].T, atol=1e-11)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_trim_periodic(tmp_path, n):
    M = manifold(n, boundaries(n)[2], MAPPINGS[0])
    V = M.space(0, dl.Orientation.STRAIGHT)
    u = random_form(V, 1)
    save(tmp_path / "t.h5", M, u=u)
    raw = post.load_form(tmp_path / "t.h5", "u", trim_periodic=False)
    trimmed = post.load_form(tmp_path / "t.h5", "u")
    assert not raw.trimmed and trimmed.trimmed
    v, w = raw["vertex"], trimmed["vertex"]
    for ax in range(n):
        if ax == 1:  # the periodic axis repeats plane 0
            assert v.shape[ax + 1] == CELLS[ax] + 1 and w.shape[ax + 1] == CELLS[ax]
            assert np.array_equal(np.take(v, [0], axis=ax + 1), np.take(v, [CELLS[ax]], axis=ax + 1))
        else:
            assert v.shape[ax + 1] == w.shape[ax + 1] == CELLS[ax] + 1
    assert np.array_equal(np.take(v, np.arange(w.shape[2]), axis=2) if n > 1 else v, w)
    X = raw.coordinates("vertex")
    assert all(x.shape == v.shape[1:-1] for x in X)
    if n > 1:
        assert X[1].max() == pytest.approx(ORIGIN[1] + LENGTHS[1])
        assert raw.measures("vertex").shape == v.shape[1:-1]


@pytest.mark.parametrize("mapping", MAPPINGS)
@pytest.mark.parametrize("n", [1, 2, 3])
def test_proxy_matches_proxy_reconstruction(tmp_path, n, mapping):
    """post.proxy equals the C++ ProxyReconstruction for every reading, location, type and boundary,
    with each layout on the bounded axes."""
    seed = 0
    for bnd, layout in [(b, u) for b in boundaries(n) for u in dl.AxisLayout]:
        # The shifted layouts need 6 cells per bounded axis.
        M = manifold(n, bnd, mapping, (layout,) * n, cells=SHIFTED_CELLS if "shifted" in layout else CELLS)
        for k in range(n + 1):
            for o in ORIENTATIONS:
                for r in (1, 2):
                    V = M.space(k, o, dl.Bundle.scalar() if r == 1 else dl.Bundle.trivial(2))
                    seed += 1
                    f = random_form(V, seed)
                    kinds = [kd for kd, ok in ((dl.FieldKind.ONE_FORM, k == 1),
                                               (dl.FieldKind.N_MINUS_ONE_FORM, k == n - 1),
                                               (dl.FieldKind.COMPONENTS, not (n == 2 and k == 1))) if ok]
                    for kind in kinds:
                        for at in (dl.ProxyLocation.CELLS, dl.ProxyLocation.VERTICES):
                            path = tmp_path / "p.h5"
                            save(path, M, f=f, p=dl.reconstruct_proxy(f, kind, at))
                            expected = post.load_form(path, "p")
                            got = post.proxy(post.load_form(path, "f"), kind.value, at.value)
                            assert (got.complex, got.orientation, got.degree, got.bundle_rank) == \
                                (expected.complex, expected.orientation, 0, expected.bundle_rank)
                            (e,), (g,) = expected.values.values(), got.values.values()
                            assert set(got.values) == set(expected.values)
                            assert np.allclose(g, e, atol=1e-12)


def test_proxy_kind_errors(tmp_path):
    M = manifold(2, boundaries(2)[0], MAPPINGS[0])
    save(tmp_path / "e.h5", M, u=random_form(M.space(1, dl.Orientation.STRAIGHT), 0),
         p=random_form(M.space(0, dl.Orientation.STRAIGHT), 0))
    u = post.load_form(tmp_path / "e.h5", "u")
    with pytest.raises(TypeError, match="say which"):
        post.proxy(u)
    with pytest.raises(TypeError):
        post.proxy(u, "components")
    p = post.load_form(tmp_path / "e.h5", "p")
    with pytest.raises(TypeError):
        post.proxy(p, "one_form")
    with pytest.raises(TypeError):
        post.vector_field(p)
    with pytest.raises(ValueError):
        post.proxy(post.load_form(tmp_path / "e.h5", "u", trim_periodic=False), "one_form")


def test_vector_field_and_magnitude(tmp_path):
    M = manifold(2, boundaries(2)[1], MAPPINGS[0])
    V1 = M.space(1, dl.Orientation.STRAIGHT)
    u = V1.from_vector_field(lambda x, y: (3.0, -4.0), kind=dl.FieldKind.ONE_FORM)
    save(tmp_path / "v.h5", M, u=u, uc=dl.reconstruct_proxy(u, dl.FieldKind.ONE_FORM))
    a = post.load_form(tmp_path / "v.h5", "u")
    v = post.vector_field(a, "one_form")
    saved = post.vector_field(post.load_form(tmp_path / "v.h5", "uc"))
    for w in (v, saved):
        ux, uy = post.vector_components(w)
        assert np.allclose(ux, 3.0) and np.allclose(uy, -4.0)
        assert np.allclose(post.magnitude(w).array(), 5.0)
    # The same cochain read as fluxes, i_F vol = F_x dy - F_y dx: F = (u_y, -u_x).
    fx, fy = post.vector_components(post.vector_field(a, "n_minus_one_form"))
    assert np.allclose(fx, -4.0) and np.allclose(fy, -3.0)


def test_time_series_and_lazy_reading(tmp_path):
    M = manifold(2, boundaries(2)[2], MAPPINGS[1])
    V = M.space(1, dl.Orientation.TWISTED, dl.Bundle.trivial(2))
    u = random_form(V, 5)
    path = tmp_path / "s.h5"
    with dl.CheckpointFile(path, "w") as f:
        f.save(M, "mesh")
        for s in range(4):
            v = u.copy()
            v *= float(s)
            f.save(v, "u", time=0.25 * s)
    whole = post.load_form(path, "u")
    assert whole.num_steps == 4 and np.allclose(whole.times, [0, 0.25, 0.5, 0.75])
    first = post.load_form(path, "u", step=1)
    for s, a in whole.values.items():
        assert np.allclose(a[2], 2 * first[s][0]) and np.allclose(a[0], 0)
    last = post.load_form(path, "u", step=-1)
    assert last.steps.tolist() == [3] and last.times.tolist() == [0.75]
    picked = post.load_form(path, "u", step=[3, 1])
    assert picked.steps.tolist() == [3, 1]
    assert np.allclose(picked["edge_x"][0], whole["edge_x"][3])
    assert post.load_form(path, "u", step=slice(1, None, 2)).steps.tolist() == [1, 3]
    assert post.load_form(path, "u", time=0.5).steps.tolist() == [2]
    with pytest.raises(ValueError):
        post.load_form(path, "u", time=0.3)
    with pytest.raises(ValueError):
        post.load_form(path, "u", step=4)
    with post.open_series(path, "u") as series:
        assert len(series) == 4 and np.allclose(series.times, whole.times)
        for s, frame in enumerate(series):
            assert frame.num_steps == 1 and np.allclose(frame["edge_y"][0], whole["edge_y"][s])
    t, l2 = post.time_series(whole, "l2")
    assert np.allclose(t, whole.times) and l2.shape == (4, 2)
    assert np.allclose(l2[2], 2 * l2[1])
    with post.open_series(path, "u") as series:
        t2, l2b = post.time_series(series, "l2")
    assert np.allclose(t2, t) and np.allclose(l2b, l2)
    assert np.allclose(whole.select(-1).array("edge_x", component=0, step=0), whole["edge_x"][3, ..., 0])
    info = post.list_forms(path)
    assert info["u"]["steps"] == 4 and info["u"]["bundle_rank"] == 2 and info["u"]["complex"] == "primal"


def test_boundary_forms_and_natural_data(tmp_path):
    M = manifold(2, boundaries(2)[2], MAPPINGS[0])  # bounded x, periodic y
    Bsp = M.boundary_space(0, dl.Orientation.STRAIGHT)
    b = random_form(Bsp, 2)
    W = M.space(1, dl.Orientation.TWISTED)  # dual-hosted
    w = random_form(W, 3)
    w.set_boundary_values(dl.BoundaryRegion.all(), lambda x, y: (1.0, 2.0), kind=dl.FieldKind.ONE_FORM)
    path = tmp_path / "b.h5"
    save(path, M, b=b, w=w)
    meta, data = post.load_boundary_form(path, "b")
    assert meta.values == {} and meta.degree == 0
    assert data.cells.shape == (2 * CELLS[1], 4) and data.values.shape == (1, 2 * CELLS[1], 1)
    X = data.coordinates()
    assert set(np.round(X[:, 0], 12)) == {ORIGIN[0], ORIGIN[0] + LENGTHS[0]}
    with pytest.raises(ValueError):
        post.load_form(path, "b")
    with pytest.raises(ValueError):
        post.load_boundary_form(path, "w")
    plain = post.load_form(path, "w")
    assert plain.boundary is None
    nat = post.load_form(path, "w", boundary_data=True).boundary
    assert nat is not None and nat.values.shape[0] == 1 and nat.cells.shape[0] == nat.values.shape[1] > 0
    assert np.all(np.isin(np.round(nat.coordinates()[:, 0], 12), [ORIGIN[0], ORIGIN[0] + LENGTHS[0]]))


@pytest.mark.parametrize("mapping", MAPPINGS)
@pytest.mark.parametrize("n", [1, 2, 3])
def test_norms(tmp_path, n, mapping):
    for bnd in boundaries(n):
        M = manifold(n, bnd, mapping)
        vol = math.prod(LENGTHS[:n])
        forms = {}
        for o in ORIENTATIONS:
            forms[f"one_{o.value}"] = M.space(0, o).from_function(lambda *x: 1.0)
            forms[f"vol_{o.value}"] = M.space(n, o).from_function(lambda *x: 2.0)
        save(tmp_path / "n.h5", M, **forms)
        for o in ORIENTATIONS:
            one = post.load_form(tmp_path / "n.h5", f"one_{o.value}")
            assert post.norms(one, "integral")[0, 0] == pytest.approx(vol)
            assert post.norms(one, "l2")[0, 0] == pytest.approx(math.sqrt(vol))
            assert post.norms(one, "max")[0, 0] == pytest.approx(1.0)
            assert post.norms(one, "l1")[0, 0] == pytest.approx(vol)
            w = post.load_form(tmp_path / "n.h5", f"vol_{o.value}")
            assert post.norms(w, "integral")[0, 0] == pytest.approx(2 * vol)
            assert post.norms(w, "max")[0, 0] == pytest.approx(2.0)
            assert post.norms(w, "l2")[0, 0] == pytest.approx(2 * math.sqrt(vol))
            assert post.norms(w, "l1")[0, 0] == pytest.approx(2 * vol)
            neg = w.with_values({s: -v for s, v in w.values.items()})
            assert post.norms(neg, "l1")[0, 0] == pytest.approx(2 * vol)  # absolute values
            assert np.allclose(post.difference(w, w).array(), 0)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_restrict(tmp_path, n):
    """Restricting a cochain is exact: the restricted fine de Rham map equals the coarse one."""
    bnd = boundaries(n)[2]
    fine, coarse = manifold(n, bnd, MAPPINGS[0]), None
    topo = dl.StagTopology((4, 5, 3)[:n], boundary=bnd)
    topo_f = dl.StagTopology(tuple(2 * c for c in (4, 5, 3)[:n]), boundary=bnd)
    coarse = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo, lengths=LENGTHS[:n], origin=ORIGIN[:n]))
    fine = dl.DiscreteManifold(topo_f, dl.RectilinearGeometry(topo_f, lengths=LENGTHS[:n], origin=ORIGIN[:n]))
    for k in range(n + 1):
        kind = dl.FieldKind.ONE_FORM if (n == 2 and k == 1) else dl.FieldKind.COMPONENTS
        m = math.comb(n, k)

        def field(*x):
            v = [sum((i + 1) * xi for i, xi in enumerate(x)) + b for b in range(m)]
            return tuple(v) if m > 1 else v[0]

        save(tmp_path / "c.h5", coarse, u=coarse.space(k, dl.Orientation.STRAIGHT).from_function(field, kind=kind))
        save(tmp_path / "f.h5", fine, u=fine.space(k, dl.Orientation.STRAIGHT).from_function(field, kind=kind))
        c = post.load_form(tmp_path / "c.h5", "u")
        f = post.load_form(tmp_path / "f.h5", "u")
        rf = post.restrict(f, c.mesh)
        for s in c.values:
            assert np.allclose(rf[s], c[s], atol=1e-12)
    W = fine.space(0, dl.Orientation.TWISTED)
    save(tmp_path / "d.h5", fine, w=random_form(W, 0))
    with pytest.raises(ValueError):
        post.restrict(post.load_form(tmp_path / "d.h5", "w"), c.mesh)


@pytest.mark.parametrize("mapping", MAPPINGS)
@pytest.mark.parametrize("n", [1, 2, 3])
def _layout_positions(layout, N, L):
    """Vertex and dual vertex planes of a bounded axis on [0, L], written out independently of MeshData."""
    if layout == "uniform_dual":
        h = L / (N + 1)
        return np.concatenate([[0], (np.arange(1, N) + 0.5) * h, [L]]), (np.arange(N) + 1) * h
    h = L / N
    x, c = np.arange(N + 1) * h, (np.arange(N) + 0.5) * h
    c0, c1, x1 = math.sqrt(3) / 6, 47 / 24 - math.sqrt(3) / 6, 25 * (9 + math.sqrt(3)) / 312
    if layout in ("shifted_dual", "shifted_both"):
        c[0], c[-1] = c0 * h, L - c0 * h
    if layout == "shifted_dual":
        c[1], c[-2] = c1 * h, L - c1 * h
    if layout == "shifted_both":
        x[1], x[-2] = x1 * h, L - x1 * h
    return x, c


@pytest.mark.parametrize("layout", ["uniform_dual", "shifted_dual", "shifted_both"])
@pytest.mark.parametrize("mapping", MAPPINGS)
@pytest.mark.parametrize("n", [1, 2, 3])
def test_irregular_layouts(tmp_path, n, mapping, layout):
    """Meshes with uniform dual cells or a shifted layout on bounded axes: positions, measures, densities
    and norms.

    Bounded x and z have the layout (uniform dual cells: h = L / (N + 1),
    boundary elements of 3h/2; shifted: dual and primal vertices next to
    the walls moved); the periodic y axis keeps uniform primal cells.
    """
    bnd = boundaries(n)[2]
    cells = SHIFTED_CELLS if "shifted" in layout else CELLS
    M = manifold(n, bnd, mapping, (layout,) * n, cells=cells)
    m = post.MeshData.from_manifold(M)
    assert m.layout == (layout, "uniform_primal", layout)[:n]
    vol = math.prod(LENGTHS[:n])
    for a in range(n):
        N, L, o = cells[a], LENGTHS[a], ORIGIN[a]
        if a == 1:
            assert not m.irregular(a) and m.spacing[a] == pytest.approx(L / N)
            continue
        assert m.irregular(a) and m.dual_uniform(a) == (layout == "uniform_dual")
        assert m.shifted(a) == (layout != "uniform_dual")
        xr, cr = _layout_positions(layout, N, L)
        assert m.spacing[a] == pytest.approx(L / (N + 1) if layout == "uniform_dual" else L / N)
        x = m.vertex_coordinates(a)
        assert np.allclose(x, o + xr)
        assert np.allclose(m.center_coordinates(a), o + cr)
        # Ghost planes mirror the interior across the walls.
        assert np.allclose(m.vertex(a, [-1, -2]), 2 * o - m.vertex(a, [1, 2]))
        assert np.allclose(m.vertex(a, [N + 1, N + 2]), 2 * (o + L) - m.vertex(a, [N - 1, N - 2]))
        assert np.allclose(m.centre(a, [-1, -2]), 2 * o - m.centre(a, [0, 1]))
        assert np.allclose(m.centre(a, [N, N + 1]), 2 * (o + L) - m.centre(a, [N - 1, N - 2]))
        bounds = np.concatenate([[0], cr, [L]])
        assert np.allclose(post.cells.axis_lengths(m, 0, a, "dual"), np.diff(bounds))
        assert np.allclose(post.cells.axis_lengths(m, 1 << a, a, "primal"), np.diff(x))
    assert m.min_spacing() == pytest.approx(min(np.diff(m.vertex_coordinates(a)).min() for a in range(n)))
    rng = np.random.default_rng(n)
    forms = {}
    for k in range(n + 1):
        for o in ORIENTATIONS:
            kind = dl.FieldKind.ONE_FORM if (n == 2 and k == 1) else dl.FieldKind.COMPONENTS
            c = rng.uniform(-1, 1, math.comb(n, k))
            g = rng.uniform(-1, 1, (math.comb(n, k), n))
            V = M.space(k, o)
            forms[f"c{k}{o.value}"] = (V.from_function(lambda *x, c=c: tuple(c) if len(c) > 1 else c[0], kind=kind), c, g)
            forms[f"l{k}{o.value}"] = (V.from_function(lambda *x, c=c, g=g: tuple(c + g @ np.array(x))
                                                       if len(c) > 1 else (c + g @ np.array(x))[0], kind=kind,
                                                       order=2), c, g)
    save(tmp_path / "d.h5", M, **{name: f for name, (f, _, _) in forms.items()})
    assert post.load_mesh(tmp_path / "d.h5") == m.__class__(**{**m.__dict__, "name": "mesh"})
    for k in range(n + 1):
        for o in ORIENTATIONS:
            # A constant form has its coefficient as density on every cell of either complex.
            a = post.load_form(tmp_path / "d.h5", f"c{k}{o.value}")
            c = forms[f"c{k}{o.value}"][1]
            da = post.density(a)
            for s in a.values:
                b = basis(n, k).index(post.cells.cell_axes(a.stratum_mask(s), n, a.complex))
                assert np.allclose(da[s][0, ..., 0], c[b], atol=1e-12)
            # A linear primal-hosted form has the function at the element midpoints as density.
            lin = post.density(post.load_form(tmp_path / "d.h5", f"l{k}{o.value}"))
            if lin.complex == "primal":
                g = forms[f"l{k}{o.value}"][2]
                for s in lin.values:
                    T = lin.stratum_mask(s)
                    idx = [np.arange(e) for e in post.cells.extent(m, T)]
                    mids = [0.5 * (m.vertex(ax, i) + m.vertex(ax, i + 1)) if T >> ax & 1 else m.vertex(ax, i)
                            for ax, i in enumerate(idx)]
                    X = np.stack(np.meshgrid(*mids, indexing="ij"), axis=-1)
                    b = basis(n, k).index(T)
                    assert np.allclose(lin[s][0, ..., 0], c[b] + X @ g[b], atol=1e-11)
        one = post.load_form(tmp_path / "d.h5", f"c0{o.value}")
        assert post.norms(one, "integral")[0, 0] == pytest.approx(vol * forms[f"c0{o.value}"][1][0])
    # The proxy of the linear primal-hosted n-form is exact at the dual vertices (off the element midpoints
    # next to the walls along x and z; it reads no neighbour along the periodic y axis, across which the
    # field is not periodic).
    for o in ORIENTATIONS:
        k = n
        if post.load_form(tmp_path / "d.h5", f"l{k}{o.value}").complex != "primal":
            continue
        p = post.proxy(post.load_form(tmp_path / "d.h5", f"l{k}{o.value}"), "components")
        c, g = forms[f"l{k}{o.value}"][1:]
        (v,) = p.values.values()
        X = np.stack(np.meshgrid(*[m.center_coordinates(a) for a in range(n)], indexing="ij"), axis=-1)
        assert np.allclose(v[0, ..., 0], c[0] + X @ g[0], atol=1e-11)


def test_mesh_data(tmp_path):
    M = manifold(3, boundaries(3)[2], MAPPINGS[1])
    save(tmp_path / "m.h5", M)
    m = post.load_mesh(tmp_path / "m.h5")
    assert m == post.MeshData.from_manifold(M).__class__(**{**post.MeshData.from_manifold(M).__dict__,
                                                            "name": "mesh"})
    assert m.periodic == (False, True, False) and m.mapping == "twisted_on_primal"
    assert m.host("straight") == "dual" and m.host("twisted") == "primal"
    assert np.allclose(m.spacing, [L / N for L, N in zip(LENGTHS, CELLS)])
    assert np.allclose(m.vertex_coordinates(0), ORIGIN[0] + np.linspace(0, LENGTHS[0], CELLS[0] + 1))
    assert np.allclose(m.center_coordinates(2)[0], ORIGIN[2] + 0.5 * LENGTHS[2] / CELLS[2])
    with pytest.raises(KeyError):
        post.load_mesh(tmp_path / "m.h5", "other")
    with pytest.raises(KeyError):
        post.load_form(tmp_path / "m.h5", "missing")


def test_format_version_1_loads(tmp_path):
    """Files written before the uniform attribute load with uniform primal cells."""
    M = manifold(2, boundaries(2)[2], MAPPINGS[0])
    u = random_form(M.space(0, dl.Orientation.STRAIGHT), 3)
    save(tmp_path / "v1.h5", M, u=u)
    with h5py.File(tmp_path / "v1.h5", "r") as h:
        assert int(h.attrs["declib_format_version"]) == 2
        g = h["meshes"]["mesh"]
        assert post.hdf5._str(g.attrs["geometry"]) == "rectilinear"
        assert post.hdf5._str(g.attrs["uniform"]) == "primal,primal"

    def to_version_1(h):
        h.attrs["declib_format_version"] = 1
        g = h["meshes"]["mesh"]
        g.attrs["geometry"] = np.bytes_(b"uniform")  # fixed length, as PETSc writes strings
        del g.attrs["uniform"]

    v1 = edited_copy(tmp_path / "v1.h5", "v1-edited.h5", to_version_1)
    m = post.load_mesh(v1)
    assert m.layout is None and m.lengths == LENGTHS[:2]
    assert not any(m.irregular(a) for a in range(2))
    with dl.CheckpointFile(v1, "r") as f:
        M2 = f.load_manifold("mesh")
        assert M2.geometry.layout == ("uniform_primal", "uniform_primal")
        assert M2.geometry.lengths == LENGTHS[:2]
        v = f.load(M2.space(0, dl.Orientation.STRAIGHT), "u")
        assert np.allclose(v.vec.getArray(), u.vec.getArray())


def test_unknown_format_version_is_refused(tmp_path):
    M = manifold(1, boundaries(1)[0], MAPPINGS[0])
    save(tmp_path / "v.h5", M, u=random_form(M.space(0, dl.Orientation.STRAIGHT), 0))
    v99 = edited_copy(tmp_path / "v.h5", "v99.h5", lambda h: h.attrs.__setitem__("declib_format_version", 99))
    with pytest.raises(ValueError, match="version 99"):
        post.load_form(v99, "u")


def test_post_imports_without_the_extension():
    """declib.post needs only NumPy and h5py; the rest of declib then raises ImportError on use."""
    code = (
        "import sys; sys.modules['declib._core'] = None; sys.modules['petsc4py'] = None\n"
        "import declib.post\n"
        "from declib import post\n"
        "import declib\n"
        "try:\n"
        "    declib.StagTopology\n"
        "except ImportError as e:\n"
        "    assert 'compiled extension' in str(e)\n"
        "else:\n"
        "    raise SystemExit('expected ImportError')\n"
    )
    python_dir = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-c", code], check=True, cwd=python_dir)


def test_shifted_layouts_in_files(tmp_path):
    """The per-axis layout attribute holds the shifted layouts at format version 2; a layout this version
    does not know is reported by both readers."""
    M = manifold(2, boundaries(2)[1], MAPPINGS[0], ("shifted_dual", "shifted_both"), cells=SHIFTED_CELLS)
    u = random_form(M.space(0, dl.Orientation.STRAIGHT), 4)
    save(tmp_path / "s.h5", M, u=u)
    with h5py.File(tmp_path / "s.h5", "r") as h:
        assert int(h.attrs["declib_format_version"]) == 2
        assert post.hdf5._str(h["meshes"]["mesh"].attrs["uniform"]) == "shifted_dual,shifted_both"
    m = post.load_mesh(tmp_path / "s.h5")
    assert m.layout == ("shifted_dual", "shifted_both")
    with dl.CheckpointFile(tmp_path / "s.h5", "r") as f:
        M2 = f.load_manifold("mesh")
        assert M2.geometry.layout == ("shifted_dual", "shifted_both")
        assert np.allclose(f.load(M2.space(0, dl.Orientation.STRAIGHT), "u").vec.getArray(), u.vec.getArray())
    graded = edited_copy(tmp_path / "s.h5", "graded.h5",
                         lambda h: h["meshes"]["mesh"].attrs.__setitem__("uniform", np.bytes_(b"shifted_dual,graded")))
    with pytest.raises(ValueError, match="unknown axis layout 'graded'"):
        post.load_mesh(graded)
    with dl.CheckpointFile(graded, "r") as f, pytest.raises(Exception, match="unknown axis layout"):
        f.load_manifold("mesh")
