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


def mesh(n, periodic, cells=(4, 3, 2), lengths=(2.0, 1.5, 1.0)):
    return MeshData("m", n, tuple(cells[:n]), tuple(lengths[:n]), (0.0,) * n, tuple(periodic[:n]))


def box_measure(piece, axes, n):
    span = [a for a in range(n) if axes >> a & 1]
    return math.prod(piece[-1][a] - piece[0][a] for a in span)


PERIODICITIES = [(False, False, False), (True, True, True), (False, True, False)]


@pytest.mark.parametrize("periodic", PERIODICITIES)
@pytest.mark.parametrize("n", [1, 2, 3])
def test_mesh_entities_counts_and_measures(n, periodic):
    m = mesh(n, periodic)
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


def test_plot_mesh_from_file_and_manifold(tmp_path):
    dl = pytest.importorskip("declib")
    if not dl.CheckpointFile.available():
        pytest.skip("DecLib++ built without HDF5")
    topo = dl.StagTopology((3, 2), boundary=dl.Boundary.GHOSTED)
    M = dl.DiscreteManifold(topo, dl.UniformGeometry(topo, lengths=(3.0, 2.0)))
    with dl.CheckpointFile(tmp_path / "m.h5", "w") as f:
        f.save(M, "mesh")
    a = n_segments(plot_mesh(tmp_path / "m.h5"))
    b = n_segments(plot_mesh(M))
    assert a == b > 0
    plt.close("all")
