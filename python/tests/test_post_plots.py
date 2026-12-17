"""Tests of the plots of declib.post (matplotlib with the Agg backend, pyvista off screen).

They check what is drawn (collections, arrays, labels), not pixels.
"""

import math

import numpy as np
import pytest

from declib.post import cells as C
from declib.post import orientation as O
from declib.post.hdf5 import MeshData

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402

from declib.post.mesh import plot_mesh  # noqa: E402


def mesh(n, periodic, cells=(4, 3, 2), lengths=(2.0, 1.5, 1.0), layout=None):
    if layout is not None and "shifted" in layout:
        cells = (6, 6, 6)  # the shifted layouts need 6 cells per bounded axis
    return MeshData("m", n, tuple(cells[:n]), tuple(lengths[:n]), (0.0,) * n, tuple(periodic[:n]),
                    layout=None if layout is None else (layout,) * n)


def box_measure(piece, axes, n):
    span = [a for a in range(n) if axes >> a & 1]
    return math.prod(piece[-1][a] - piece[0][a] for a in span)


PERIODICITIES = [(False, False, False), (True, True, True), (False, True, False)]


@pytest.mark.parametrize("layout", [None, "uniform_dual", "shifted_dual", "shifted_both"])
@pytest.mark.parametrize("periodic", PERIODICITIES)
@pytest.mark.parametrize("n", [1, 2, 3])
def test_mesh_entities_counts_and_measures(n, periodic, layout):
    m = mesh(n, periodic, layout=layout)
    vol = math.prod(m.lengths)
    for k in range(n + 1):
        p = C.mesh_entities(m, "primal", k)
        assert len(p["centers"]) == sum(math.prod(C.extent(m, A)) for A in C.strata(n, k))
        assert np.all(p["storage"] == p["primal"])
        if k == n:
            assert sum(box_measure(pc, (1 << n) - 1, n) for pc in p["pieces"]) == pytest.approx(vol)
        d = C.mesh_entities(m, "dual", k)
        inner = d["kind"] != "boundary"
        # One dual k-cell crosses each primal (n-k)-cell.
        assert inner.sum() == sum(math.prod(C.extent(m, T)) for T in C.strata(n, n - k))
        # Extended boundary dual k-cells pair with primal boundary (n-1-k)-cells.
        nb = 0 if k == n else (C.mesh_entities(m, "primal", n - 1 - k, part="boundary")["centers"].shape[0])
        assert (~inner).sum() == nb
        # The dual n-cells tile the domain, half cells included.
        if k == n:
            assert sum(box_measure(pc, d["axes"][c], n)
                       for pc, c in zip(d["pieces"], d["piece_cell"])) == pytest.approx(vol)
            assert np.allclose(sorted(C.measures(m, T, "dual").sum() for T in [0]), vol)
        # Interior and boundary split all cells.
        for cx in ("primal", "dual"):
            for half in (False, True):
                a = len(C.mesh_entities(m, cx, k, "all")["centers"])
                i = len(C.mesh_entities(m, cx, k, "interior", half)["centers"])
                b = len(C.mesh_entities(m, cx, k, "boundary", half)["centers"])
                assert a == i + b
        if all(periodic[:n]):
            assert len(C.mesh_entities(m, "primal", k, "boundary")["centers"]) == 0
            assert (~inner).sum() == 0


def test_mesh_entities_2d_bounded():
    m = mesh(2, (False, False), cells=(4, 3))
    N, M = 4, 3
    assert len(C.mesh_entities(m, "primal", 1)["centers"]) == N * (M + 1) + M * (N + 1)
    assert len(C.mesh_entities(m, "primal", 1, "boundary")["centers"]) == 2 * (N + M)
    d1 = C.mesh_entities(m, "dual", 1)
    assert (d1["kind"] == "half").sum() == 2 * (N + M)
    # Corner vertices have an extended dual edge in each of their two faces.
    corner = [i for i, s in enumerate(d1["primal"]) if s[0] == 0 and s[1] in (0, N) and s[2] in (0, M)]
    assert len(corner) == 4
    assert all((d1["piece_cell"] == c).sum() == 2 for c in corner)
    # Storage slots of extended cells sit at -1 or N along the face axis.
    for s, kind in zip(d1["storage"], d1["kind"]):
        if kind == "boundary":
            assert s[1] in (-1, N) or s[2] in (-1, M)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_quadrature_tangents_normals(n):
    m = mesh(n, PERIODICITIES[2])
    for order, npts in ((0, 1), (2, 2), (4, 3)):
        for cx in ("primal", "dual"):
            for k in range(n + 1):
                e = C.mesh_entities(m, cx, k, quadrature=order)
                assert len(e["points"]) == len(e["pieces"]) * npts ** k
                # The weights integrate 1 exactly: they sum to the measure of each piece.
                tot = sum(box_measure(p, e["axes"][c], n) for p, c in zip(e["pieces"], e["piece_cell"]))
                assert e["weights"].sum() == pytest.approx(tot)
                # Points lie inside their piece.
                if k == 1:
                    for t, c in zip(e["tangents"], e["point_cell"]):
                        assert np.allclose(t, O.tangent(e["axes"][c], n))
                        assert np.linalg.norm(t) == pytest.approx(1)
                if k == n - 1:
                    for v, c in zip(e["normals"], e["point_cell"]):
                        assert np.allclose(v, O.normal(e["axes"][c], n))
    # Outer orientation: T ^ dx^A = vol gives (-1)^c e_c for the missing axis c.
    assert O.normal(0b01, 2) == (0.0, -1.0) and O.normal(0b10, 2) == (1.0, 0.0)
    assert O.normal(0b110, 3) == (1.0, 0.0, 0.0) and O.normal(0b101, 3) == (0.0, -1.0, 0.0)
    assert O.normal(0b011, 3) == (0.0, 0.0, 1.0)
    assert O.complement_sign(0b101, 3) == -1 and O.complement_sign(0b011, 3) == 1


def collections(ax, kind):
    return [c for c in ax.collections if isinstance(c, kind)]


def n_segments(ax):
    return sum(len(c.get_segments()) for c in collections(ax, LineCollection))


@pytest.mark.parametrize("periodic", PERIODICITIES[:3])
def test_plot_mesh_2d_counts_and_styles(periodic):
    m = mesh(2, periodic)
    count = {(cx, part): sum(1 for _ in C.mesh_entities(m, cx, 1, part)["pieces"])
             for cx in ("primal", "dual") for part in ("all", "interior", "boundary")}
    for which in ("primal", "dual", "both"):
        for part in ("all", "interior", "boundary"):
            if part == "boundary" and all(periodic[:2]):
                with pytest.warns(RuntimeWarning):
                    ax = plot_mesh(m, which=which, part=part, entities=("edges",))
            else:
                ax = plot_mesh(m, which=which, part=part, entities=("edges",))
            cxs = ("primal", "dual") if which == "both" else (which,)
            assert n_segments(ax) == sum(count[cx, part] for cx in cxs)
            if which == "both" and count["dual", part]:
                dual = [c for c in collections(ax, LineCollection) if
                        matplotlib.colors.same_color(c.get_colors()[0], "#c2410c")]
                assert dual and all(ls[1] is not None for c in dual for ls in c.get_linestyles())
            plt.close("all")
    ax = plot_mesh(m, entities=("faces",), which="primal")
    assert sum(len(c.get_paths()) for c in collections(ax, PolyCollection)) == math.prod(m.cells)
    plt.close("all")


def test_plot_mesh_2d_quadrature_arrows_labels():
    m = mesh(2, (False, False))
    ax = plot_mesh(m, which="primal", quadrature=2, quadrature_on=("edges",), tangents=True, normals=True,
                   labels="ijk", labels_on=("vertices",))
    e = C.mesh_entities(m, "primal", 1, quadrature=2)
    quivers = [c for c in ax.collections if isinstance(c, matplotlib.quiver.Quiver)]
    assert len(quivers) == 2  # tangents and normals of the edges
    for q, key in zip(quivers, ("tangents", "normals")):
        assert np.allclose(np.column_stack([q.U, q.V]) / (0.3 * min(m.spacing)), e[key])
        assert np.allclose(q.get_offsets(), e["points"])
    texts = sorted(t.get_text() for t in ax.texts)
    assert len(texts) == (m.cells[0] + 1) * (m.cells[1] + 1) and "(0,0)" in texts and "(4,3)" in texts
    plt.close("all")
    ax = plot_mesh(m, which="dual", labels="natural", labels_on=("vertices",), entities=("vertices",))
    texts = [t.get_text() for t in ax.texts]
    assert texts.count("bdry") == 2 * (m.cells[0] + m.cells[1])
    assert sorted(int(t) for t in texts if t != "bdry") == list(range(math.prod(m.cells)))
    plt.close("all")
    ax = plot_mesh(m, which="dual", labels="stratum", labels_on=("edges",), entities=())
    assert any(t.get_text().startswith("DOWN (") for t in ax.texts)
    plt.close("all")


def test_plot_mesh_1d_and_errors():
    m = mesh(1, (False,), cells=(5,))
    ax = plot_mesh(m, quadrature=True, tangents=True)
    assert n_segments(ax) == 5 + 6  # 5 primal edges, 6 dual edges (4 full, 2 half)
    plt.close("all")
    with pytest.raises(ValueError):
        plot_mesh(m, which="neither")
    with pytest.raises(ValueError):
        plot_mesh(m, labels="names")
    with pytest.raises(ValueError):
        plot_mesh(m, entities=("blobs",))
    with pytest.raises(TypeError):
        plot_mesh(42)


def test_plot_mesh_3d():
    pv = pytest.importorskip("pyvista")
    m = mesh(3, (False, False, True), cells=(3, 2, 2))
    pl = plot_mesh(m, which="both", off_screen=True, entities=("vertices", "edges", "faces"),
                   quadrature=2, tangents=True, normals=True, labels="ijk")
    assert isinstance(pl, pv.Plotter)
    meshes = [getattr(a.mapper, "dataset", None) for a in pl.renderer.actors.values() if getattr(a, "mapper", None)]
    nlines = sum(d.n_lines for d in meshes if d is not None and d.n_lines)
    prim = len(C.mesh_entities(m, "primal", 1)["pieces"])
    dual = len(C.mesh_entities(m, "dual", 1)["pieces"])
    assert nlines >= prim + dual  # dual lines are split into dashes
    pl.close()
    pl = plot_mesh(m, which="primal", part="boundary", off_screen=True, entities=("edges",))
    meshes = [getattr(a.mapper, "dataset", None) for a in pl.renderer.actors.values() if getattr(a, "mapper", None)]
    assert sum(d.n_lines for d in meshes if d is not None and d.n_lines) == \
        len(C.mesh_entities(m, "primal", 1, "boundary")["pieces"])
    pl.close()


def test_irregular_meshes_plot():
    """Meshes with uniform dual cells draw their irregular boundary elements where they are."""
    m = mesh(2, (False, True), layout="uniform_dual")
    fig, ax = plt.subplots()
    plot_mesh(m, which="both", ax=ax)
    segs = np.concatenate([c.get_segments() for c in ax.collections if isinstance(c, LineCollection)])
    xs = np.unique(np.round(segs[:, :, 0], 12))
    # Primal vertex planes at 0, 3h/2, 5h/2, 7h/2, L and dual planes at h, 2h, 3h, 4h (h = L / 5).
    h = 2.0 / 5
    for x in (0, 1.5 * h, 2.5 * h, 3.5 * h, 2.0, h, 2 * h, 3 * h, 4 * h):
        assert np.isclose(xs, x).any(), x
    plt.close(fig)
    pv = pytest.importorskip("pyvista")
    from declib.post.plot3d import image_grid
    g = image_grid(mesh(3, (False, True, False), layout="uniform_dual"))
    assert isinstance(g, pv.RectilinearGrid)
    assert np.allclose(g.x, [0, 0.6, 1.0, 1.4, 2.0])  # h = 2 / 5
    gs = image_grid(mesh(3, (False, True, False), layout="shifted_both"))
    assert isinstance(gs, pv.RectilinearGrid)
    x1 = 25 * (9 + math.sqrt(3)) / 312 / 3  # h = 2 / 6
    assert np.allclose(gs.x, [0, x1, 2 / 3, 1, 4 / 3, 2 - x1, 2])
    assert isinstance(image_grid(mesh(3, (False, True, False))), pv.ImageData)


def mapped_mesh(n, periodic, degree=2, cells=(4, 3, 2), eps=0.05):
    """A curved mesh on the unit box: x = xi + eps * prod sin(2 pi xi) (1, ..., 1), interpolated at the nodes."""
    from declib.post import curvilinear as CV

    ref = mesh(n, periodic, cells=cells, lengths=(1.0, 1.0, 1.0))
    grids = np.meshgrid(*(CV.reference_nodes(ref, a, degree) for a in range(n)), indexing="ij")
    xi = np.stack(grids, axis=-1)
    nodes = xi + eps * np.prod(np.sin(2 * np.pi * xi), axis=-1, keepdims=True)
    return MeshData("m", n, ref.cells, ref.lengths, ref.origin, ref.periodic, geometry="polynomial",
                    degree=degree, nodes=nodes)


@pytest.mark.parametrize("degree", [4, 5])
def test_mapped_mesh_high_degree(degree):
    """Gauss-Lobatto nodes of degrees 4 and 5: the map is exact at the nodes and the cells tile the box."""
    from declib.post import curvilinear as CV

    t = CV.local_nodes(degree)
    assert len(t) == degree + 1 and t[0] == 0 and t[-1] == 1 and np.allclose(t, 1 - t[::-1])
    m = mapped_mesh(2, (False, True), degree=degree)
    xi = np.stack(np.meshgrid(*(CV.reference_nodes(m, a) for a in range(2)), indexing="ij"), axis=-1)
    assert np.allclose(m.map(xi), m.nodes)
    for c in ("primal", "dual"):
        assert C.measures(m, 3 if c == "primal" else 0, c).sum() == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("periodic", PERIODICITIES)
@pytest.mark.parametrize("n", [1, 2, 3])
def test_mapped_mesh_entities(n, periodic):
    """On a mapped mesh, cells tile the domain, quadrature weights add up to the measures, points are mapped."""
    m = mapped_mesh(n, periodic)
    assert m.mapped and m.reference().geometry == "rectilinear"
    # Exact at the nodes; the map preserves the unit box (the perturbation vanishes on its faces).
    from declib.post import curvilinear as CV
    xi = np.stack(np.meshgrid(*(CV.reference_nodes(m, a) for a in range(n)), indexing="ij"), axis=-1)
    assert np.allclose(m.map(xi), m.nodes)
    for c in ("primal", "dual"):
        top = C.measures(m, (1 << n) - 1 if c == "primal" else 0, c)
        assert top.sum() == pytest.approx(1.0, rel=1e-12)
    for k in range(n + 1):
        for c in ("primal", "dual"):
            e = C.mesh_entities(m, c, k, quadrature=4)
            per_cell = np.bincount(e["point_cell"], weights=e["weights"], minlength=len(e["centers"]))
            ref = {}
            for mask in C.strata(n, k if c == "primal" else n - k):
                ref[mask] = C.measures(m, mask, c)
            want = np.array([ref[s[0]][tuple(s[1:1 + n])] for s in e["storage"]
                             if s[0] in ref and all(0 <= s[1 + a] < ref[s[0]].shape[a] for a in range(n))])
            interior = np.array([s[0] in ref and all(0 <= s[1 + a] < ref[s[0]].shape[a] for a in range(n))
                                 for s in e["storage"]])
            if k > 0:
                assert per_cell[interior] == pytest.approx(want, rel=1e-3)
            if k == 1:
                assert e["segments"].shape[1] >= 8 and np.allclose(np.linalg.norm(e["tangents"], axis=1), 1)
            if k >= 2:
                assert e["quads"].shape[-2:] == (4, n)
            assert np.all(np.isfinite(e["centers"]))


def test_mapped_mesh_plots():
    m1 = mapped_mesh(1, (False,), cells=(6,))
    ax = plot_mesh(m1, which="both")
    assert ax.get_xlim()[1] > 1.0
    plt.close("all")
    m2 = mapped_mesh(2, (True, False), degree=3)
    fig, ax = plt.subplots()
    plot_mesh(m2, which="both", ax=ax, quadrature=2, tangents=True, normals=True)
    segs = np.concatenate([c.get_segments() for c in ax.collections if isinstance(c, LineCollection)])
    assert len(segs) >= 8 * len(C.mesh_entities(m2, "primal", 1)["pieces"])  # curved edges are polylines
    plt.close(fig)
    pv = pytest.importorskip("pyvista")
    from declib.post.plot3d import image_grid
    m3 = mapped_mesh(3, (False, True, False))
    g = image_grid(m3)
    assert isinstance(g, pv.StructuredGrid) and g.n_points == 5 * 4 * 3
    assert np.allclose(g.bounds, (0, 1, 0, 1, 0, 1))
    pl = plot_mesh(m3, which="both", off_screen=True, entities=("edges", "faces"))
    assert isinstance(pl, pv.Plotter)
    pl.close()


def test_plot_mesh_from_file_and_manifold(tmp_path):
    dl = pytest.importorskip("declib")
    if not dl.CheckpointFile.available():
        pytest.skip("DecLib++ built without HDF5")
    topo = dl.StagTopology((3, 2), boundary=dl.Boundary.GHOSTED)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo, lengths=(3.0, 2.0)))
    with dl.CheckpointFile(tmp_path / "m.h5", "w") as f:
        f.save(M, "mesh")
    a = n_segments(plot_mesh(tmp_path / "m.h5"))
    b = n_segments(plot_mesh(M))
    assert a == b > 0
    plt.close("all")


# ---------------------------------------------------------------------------
# Field plots

from declib import post  # noqa: E402


@pytest.fixture(scope="module")
def dl():
    dl = pytest.importorskip("declib")
    if not dl.CheckpointFile.available():
        pytest.skip("DecLib++ built without HDF5")
    return dl


def write(dl, path, n, cells, bnd, mapping=None, **forms):
    """Save forms built by callables M -> Form on one mesh; returns {name: FormData}."""
    topo = dl.StagTopology(cells, boundary=bnd)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo, lengths=(1.0,) * n), mapping)
    with dl.CheckpointFile(path, "w") as f:
        f.save(M, "mesh")
        for name, make in forms.items():
            f.save(make(M), name)
    return {name: post.load_form(path, name) for name in forms}


def test_plot_1d(dl, tmp_path):
    S, T = dl.Orientation.STRAIGHT, dl.Orientation.TWISTED
    for bnd in (dl.Boundary.PERIODIC, dl.Boundary.GHOSTED):
        d = write(dl, tmp_path / "a.h5", 1, (8,), (bnd,),
                  p0=lambda M: M.space(0, S).from_function(lambda x: math.sin(6 * x)),
                  d0=lambda M: M.space(0, T).from_function(lambda x: math.sin(6 * x)),
                  p1=lambda M: M.space(1, S).from_function(lambda x: 1 + x),
                  d1=lambda M: M.space(1, T).from_function(lambda x: 1 + x),
                  v=lambda M: M.space(0, S, dl.Bundle.trivial(2)).from_function(lambda x: (x, -x)))
        periodic = bnd == dl.Boundary.PERIODIC
        ax = post.plot_1d(d["p0"])
        (line,) = ax.lines
        y = line.get_ydata()
        assert len(y) == 9 and np.allclose(y[:-1 if periodic else None][:8], d["p0"].array()[:8])
        if periodic:
            assert y[-1] == y[0]
        plt.close("all")
        ax = post.plot_1d(d["d0"])
        x = ax.lines[0].get_xdata()
        assert x[0] == 0 and x[-1] == 1 and np.allclose(ax.lines[0].get_ydata()[1:-1], d["d0"].array())
        plt.close("all")
        for name, cx in (("p1", "primal"), ("d1", "dual")):
            ax = post.plot_1d(d[name])
            st = [p for p in ax.patches]
            assert len(st) == 1
            sd = st[0].get_data()
            vals, edges = sd.values, sd.edges
            dens = post.density(d[name]).array()
            if cx == "primal":
                assert np.allclose(vals, dens) and len(edges) == 9
            else:
                assert len(edges) == len(vals) + 1 == 10  # 8 or 9 dual cells (+ the wrapped half), half cells at the ends
                assert np.allclose(vals[:len(dens)], dens)
                assert edges[1] == pytest.approx(1 / 16)  # half cell at x_0
            assert np.allclose(vals, 1 + 0.5 * (edges[1:] + edges[:-1]), atol=1e-12) or periodic
            plt.close("all")
        ax = post.plot_1d(d["p1"], style="points", density=False)
        assert np.allclose(ax.lines[0].get_ydata(), d["p1"].array())
        plt.close("all")
        ax = post.plot_1d(d["v"])
        assert len(ax.lines) == 2  # one line per component
        plt.close("all")
    with pytest.raises(TypeError, match="plot_scalar_2d"):
        two = write(dl, tmp_path / "b.h5", 2, (4, 4), (dl.Boundary.PERIODIC,) * 2,
                    u=lambda M: M.space(0, S).zeros())
        post.plot_1d(two["u"])


def test_plot_1d_boundary_data(dl, tmp_path):
    T = dl.Orientation.TWISTED

    def make(M):
        w = M.space(0, T).from_function(lambda x: x)
        w.set_boundary_values(dl.BoundaryRegion.all(), lambda x: 5.0)
        return w

    path = tmp_path / "bd.h5"
    write(dl, path, 1, (6,), (dl.Boundary.GHOSTED,), w=make)
    ax = post.plot_1d(post.load_form(path, "w", boundary_data=True))
    marks = [ln for ln in ax.lines if ln.get_marker() == "s"]
    assert len(marks) == 1 and len(marks[0].get_xdata()) == 2
    plt.close("all")


def quadmesh(ax):
    from matplotlib.collections import QuadMesh

    (q,) = [c for c in ax.collections if isinstance(c, QuadMesh)]
    return q


def test_plot_scalar_2d(dl, tmp_path):
    S, T = dl.Orientation.STRAIGHT, dl.Orientation.TWISTED
    f = lambda x, y: x + 2 * y  # noqa: E731
    for bnd in ((dl.Boundary.GHOSTED,) * 2, (dl.Boundary.GHOSTED, dl.Boundary.PERIODIC)):
        d = write(dl, tmp_path / "s.h5", 2, (4, 3), bnd,
                  p0=lambda M: M.space(0, S).from_function(f), d0=lambda M: M.space(0, T).from_function(f),
                  p2=lambda M: M.space(2, S).from_function(f), d2=lambda M: M.space(2, T).from_function(f),
                  v=lambda M: M.space(0, S, dl.Bundle.trivial(2)).zeros(),
                  u=lambda M: M.space(1, S).zeros())
        periodic_y = bnd[1] == dl.Boundary.PERIODIC
        # Primal 2-form and dual 0-form fill the primal elements.
        for name in ("p2", "d0"):
            q = quadmesh(post.plot_scalar_2d(d[name]))
            assert np.allclose(q.get_array().reshape(4, 3), post.density(d[name]).array())
            plt.close("all")
        # Dual 2-form fills the dual cells: 4+2 by 3+2 bounded, 3+1 periodic in y.
        q = quadmesh(post.plot_scalar_2d(d["d2"]))
        a = q.get_array().reshape(5, 4)  # one value per vertex; periodic y adds the end half of the cell around y_0
        dens = post.density(d["d2"]).array()
        assert np.allclose(a[:, :dens.shape[1]], dens)
        if periodic_y:
            assert np.allclose(a[:, -1], a[:, 0])
        plt.close("all")
        # Primal 0-form: smooth shading through the vertex values.
        q = quadmesh(post.plot_scalar_2d(d["p0"]))
        assert q.get_array().size == 5 * 4
        plt.close("all")
        ax = post.plot_scalar_2d(d["p0"], style="contourf", levels=5)
        assert len(ax.collections) >= 1
        plt.close("all")
        with pytest.raises(ValueError, match="component"):
            post.plot_scalar_2d(d["v"])
        post.plot_scalar_2d(d["v"], component=1)
        plt.close("all")
        with pytest.raises(TypeError, match="plot_vector_2d"):
            post.plot_scalar_2d(d["u"])


def test_plot_vector_2d(dl, tmp_path):
    S = dl.Orientation.STRAIGHT
    field = lambda x, y: (math.cos(3 * y), x * x)  # noqa: E731
    for mapping in (dl.GridMapping.straight_on_primal(), dl.GridMapping.twisted_on_primal()):
        d = write(dl, tmp_path / "v.h5", 2, (6, 5), (dl.Boundary.GHOSTED, dl.Boundary.PERIODIC), mapping,
                  u=lambda M: M.space(1, S).from_vector_field(field, kind=dl.FieldKind.ONE_FORM),
                  uc=lambda M: dl.reconstruct_proxy(M.space(1, S).from_vector_field(field, kind=dl.FieldKind.ONE_FORM),
                                                    dl.FieldKind.ONE_FORM),
                  p=lambda M: M.space(0, S).zeros())
        with pytest.raises(TypeError, match="say which"):
            post.plot_vector_2d(d["u"])
        for kind in ("one_form", "n_minus_one_form"):
            for at in ("cells", "vertices"):
                ax = post.plot_vector_2d(d["u"], kind=kind, location=at, stride=1)
                q = [c for c in ax.collections if isinstance(c, matplotlib.quiver.Quiver)][0]
                U, V = post.vector_components(post.proxy(d["u"], kind, at))
                assert np.allclose(q.U, U.ravel()) and np.allclose(q.V, V.ravel())
                plt.close("all")
        ax = post.plot_vector_2d(d["uc"], stride=2)
        q = [c for c in ax.collections if isinstance(c, matplotlib.quiver.Quiver)][0]
        U, _ = post.vector_components(d["uc"])
        assert np.allclose(q.U, U[::2, ::2].ravel())
        plt.close("all")
        ax = post.plot_vector_2d(d["u"], kind="one_form", style="magnitude", arrows=True, stride=1)
        mag = post.magnitude(post.proxy(d["u"], "one_form")).array()
        assert np.allclose(quadmesh(ax).get_array().reshape(mag.shape), mag)
        q = [c for c in ax.collections if isinstance(c, matplotlib.quiver.Quiver)][0]
        assert np.allclose(np.hypot(q.U, q.V)[mag.ravel() > 0], 1.0)
        plt.close("all")
        with pytest.raises(TypeError, match="plot_scalar_2d"):
            post.plot_vector_2d(d["p"])


def test_plot_2d_update_in_place(dl, tmp_path):
    from declib.post.plot2d import _draw_scalar_2d, _draw_vector_2d

    S = dl.Orientation.STRAIGHT
    path = tmp_path / "t.h5"
    topo = dl.StagTopology((4, 4), boundary=dl.Boundary.GHOSTED)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    with dl.CheckpointFile(path, "w") as f:
        f.save(M, "mesh")
        for s in range(2):
            f.save(M.space(2, S).from_function(lambda x, y, s=s: x + s), "w", time=float(s))
            f.save(M.space(1, S).from_vector_field(lambda x, y, s=s: (1.0 + s, 0.0), kind=dl.FieldKind.ONE_FORM),
                   "u", time=float(s))
    w = post.load_form(path, "w")
    ax, update = _draw_scalar_2d(w, 0)
    update(w, 1)
    assert np.allclose(quadmesh(ax).get_array().reshape(4, 4), post.density(w).array(step=1))
    plt.close("all")
    u = post.load_form(path, "u")
    ax, update = _draw_vector_2d(u, 0, kind="one_form", stride=1)
    update(u, 1)
    q = [c for c in ax.collections if isinstance(c, matplotlib.quiver.Quiver)][0]
    assert np.allclose(q.U, 2.0)
    plt.close("all")


def test_plot_3d(dl, tmp_path):
    pv = pytest.importorskip("pyvista")
    S, T = dl.Orientation.STRAIGHT, dl.Orientation.TWISTED
    f = lambda x, y, z: x + 2 * y - z  # noqa: E731
    d = write(dl, tmp_path / "c.h5", 3, (4, 3, 5), (dl.Boundary.GHOSTED, dl.Boundary.PERIODIC, dl.Boundary.GHOSTED),
              p0=lambda M: M.space(0, S).from_function(f), d0=lambda M: M.space(0, T).from_function(f),
              p3=lambda M: M.space(3, S).from_function(f),
              F=lambda M: M.space(2, S).from_vector_field(lambda x, y, z: (1.0, 2.0, 3.0),
                                                          kind=dl.FieldKind.N_MINUS_ONE_FORM),
              u=lambda M: M.space(1, S).from_vector_field(lambda x, y, z: (0.0, 0.0, 2.0),
                                                          kind=dl.FieldKind.ONE_FORM))
    from declib.post.plot3d import _ScalarView, image_grid

    def npts(ds):
        return sum(b.n_points for b in ds) if isinstance(ds, pv.MultiBlock) else ds.n_points

    def datasets(pl):
        return [a.mapper.dataset for a in pl.renderer.actors.values()
                if getattr(a, "mapper", None) is not None and getattr(a.mapper, "dataset", None) is not None]

    for name, assoc in (("p0", "point"), ("d0", "cell"), ("p3", "cell")):
        for style in ("slices", "volume", "isosurface", "clip"):
            pl = post.plot_scalar_3d(d[name], style=style, off_screen=True, show_mesh=True)
            assert isinstance(pl, pv.Plotter)
            # Everything drawn is still there after the function returned (filter outputs are kept).
            assert all(npts(ds) > 0 for ds in datasets(pl))
            pl.close()
        pl = pv.Plotter(off_screen=True)
        stratum, v = next(iter(post.density(d[name]).values.items()))
        view = _ScalarView(pl, d[name], stratum, v[0, ..., 0], "x", "slices", None, None, None, "viridis", False)
        arr = view.grid.point_data["x"] if assoc == "point" else view.grid.cell_data["x"]
        g = image_grid(d[name].mesh)
        assert view.assoc == assoc
        expected = v[0, ..., 0]
        if assoc == "point":  # periodic y: plane 0 repeated
            expected = np.concatenate([expected, expected[:, :1]], axis=1)
            assert arr.size == g.n_points
        else:
            assert arr.size == g.n_cells
        assert np.allclose(arr, expected.ravel(order="F"))
        pl.close()
    pl = post.plot_vector_3d(d["F"], off_screen=True, stride=1)
    glyph_meshes = [a.mapper.dataset for a in pl.renderer.actors.values()
                    if getattr(a, "mapper", None) is not None and getattr(a.mapper, "dataset", None) is not None
                    and "magnitude" in a.mapper.dataset.array_names]
    assert glyph_meshes and np.allclose(glyph_meshes[0]["magnitude"], math.sqrt(14))
    assert all(npts(ds) > 0 for ds in datasets(pl))
    pl.close()
    # The update used by animations keeps every drawn dataset alive and filled.
    import gc

    from declib.post.plot3d import _draw_scalar_3d, _draw_vector_3d

    for draw, form, kw in ((_draw_scalar_3d, d["d0"], {"style": "isosurface", "show_mesh": True}),
                           (_draw_scalar_3d, d["p0"], {"style": "slices"}),
                           (_draw_vector_3d, d["F"], {}),
                           (_draw_vector_3d, d["u"], {"style": "magnitude", "magnitude_style": "clip"})):
        pl, update = draw(form, off_screen=True, **kw)
        update(form, 0)
        del update
        gc.collect()
        assert all(npts(ds) > 0 for ds in datasets(pl))
        pl.close()
    png = own_dir(tmp_path) / "m.png"
    pl = post.plot_vector_3d(d["u"], style="magnitude", off_screen=True, screenshot=str(png))
    assert png.stat().st_size > 0
    pl.close()
    with pytest.raises(TypeError, match="plot_vector_3d"):
        post.plot_scalar_3d(d["F"])
    with pytest.raises(TypeError, match="plot_scalar_3d"):
        post.plot_vector_3d(d["p0"])


# ---------------------------------------------------------------------------
# Animations


def write_series(dl, path, n, steps=4, cells=6):
    """A travelling wave u (0-form) and a 1-form w saved at ``steps`` times on a periodic mesh."""
    S = dl.Orientation.STRAIGHT
    topo = dl.StagTopology((cells,) * n, boundary=dl.Boundary.PERIODIC)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))
    with dl.CheckpointFile(path, "w") as f:
        f.save(M, "mesh")
        for s in range(steps):
            c = 0.1 * s
            f.save(M.space(0, S).from_function(lambda *x, c=c: (1 + s) * math.sin(2 * math.pi * (x[0] - c))),
                   "u", time=c)
            if n > 1:
                f.save(M.space(1, S).from_vector_field(
                    lambda *x, c=c: (math.sin(2 * math.pi * (x[0] - c)),) + (1.0,) * (n - 1),
                    kind=dl.FieldKind.ONE_FORM), "w", time=c)
    return path


def own_dir(tmp_path):
    """A directory of this rank's own under ``tmp_path`` (shared by the ranks of
    an MPI run): every rank writes its own images, so that no rank reads a file
    that another one is still writing."""
    from petsc4py import PETSc

    path = tmp_path / f"rank{PETSc.COMM_WORLD.getRank()}"
    path.mkdir(exist_ok=True)
    return path


def gif_frames(path):
    from PIL import Image

    with Image.open(path) as im:
        return im.n_frames


@pytest.mark.filterwarnings("ignore:Animation was deleted")
def test_animate_1d_2d(dl, tmp_path):
    pytest.importorskip("PIL")
    from matplotlib.animation import FuncAnimation

    p1 = write_series(dl, tmp_path / "a1.h5", 1)
    out_dir = own_dir(tmp_path)
    assert post.default_plot(post.load_form(p1, "u", step=0)) is post.plot_1d
    out = post.animate(p1, "u", out_dir / "u1.gif", fps=4)
    assert out == str(out_dir / "u1.gif") and gif_frames(out) == 4
    # Global limits: the y range covers every step (amplitude 1 + s, s = 0..3).
    anim = post.animate(p1, "u", steps=[0, -1])
    assert isinstance(anim, FuncAnimation)
    lo, hi = anim._fig.axes[0].get_ylim()
    assert lo < -3.9 and hi > 3.9
    anim = post.animate(p1, "u", steps=slice(0, None, 2), clim="per_frame", title="step {step}")
    assert anim._fig.axes[0].get_title() == "step 0"
    plt.close("all")

    p2 = write_series(dl, tmp_path / "a2.h5", 2)
    assert post.default_plot(post.load_form(p2, "u", step=0)) is post.plot_scalar_2d
    assert post.default_plot(post.load_form(p2, "w", step=0)) is post.plot_vector_2d
    assert gif_frames(post.animate(p2, "u", out_dir / "u2.gif", steps=slice(1, 3))) == 2
    assert gif_frames(post.animate(p2, "w", out_dir / "w2.gif", kind="one_form")) == 4
    assert gif_frames(post.animate(p2, "w", out_dir / "m2.gif", kind="one_form", style="magnitude",
                                   clim=(0.0, 2.0))) == 4
    anim = post.animate(p2, "u", clim=(-1.0, 1.0), title=lambda t: f"{t:.1f}")
    qm = quadmesh(anim._fig.axes[0])
    assert qm.get_clim() == (-1.0, 1.0)
    assert anim._fig.axes[0].get_title() == "0.0"
    plt.close("all")

    with pytest.raises(ValueError, match="clim"):
        post.animate(p1, "u", clim="bad")
    with pytest.raises(ValueError, match="format"):
        post.animate(p1, "u", out_dir / "u.avi")
    with pytest.raises(ValueError, match="no steps"):
        post.animate(p1, "u", steps=[])
    with pytest.raises(TypeError, match="plot must be"):
        post.animate(p1, "u", plot=print)
    plt.close("all")


@pytest.mark.filterwarnings("ignore:Animation was deleted")
def test_animate_3d(dl, tmp_path):
    pytest.importorskip("pyvista")
    pytest.importorskip("PIL")
    p3 = write_series(dl, tmp_path / "a3.h5", 3, steps=3, cells=4)
    out_dir = own_dir(tmp_path)
    assert post.default_plot(post.load_form(p3, "w", step=0)) is post.plot_vector_3d
    assert gif_frames(post.animate(p3, "u", out_dir / "u3.gif")) == 3
    assert gif_frames(post.animate(p3, "w", out_dir / "w3.gif", kind="one_form", stride=1)) == 3
    with pytest.raises(ValueError, match="output file"):
        post.animate(p3, "u")
