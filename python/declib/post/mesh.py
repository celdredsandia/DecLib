"""Mesh plots: primal and dual complexes, boundary pieces, quadrature points, tangents, normals and labels.

1D and 2D meshes are drawn with matplotlib, 3D meshes with pyvista.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Sequence

import numpy as np

from declib.post import cells as _cells
from declib.post.hdf5 import FormData, MeshData, load_mesh

PRIMAL_COLOR = "#1d4ed8"  # the docs figures' blue
DUAL_COLOR = "#c2410c"  # and orange
FAMILIES = ("vertices", "edges", "faces", "cells")
LABEL_KINDS = ("ijk", "natural", "stratum")
MAX_LABELS = 2000


def _as_mesh(mesh) -> MeshData:
    if isinstance(mesh, MeshData):
        return mesh
    if isinstance(mesh, FormData):
        return mesh.mesh
    if isinstance(mesh, str | os.PathLike):
        return load_mesh(mesh)
    if hasattr(mesh, "topology") and hasattr(mesh, "geometry"):
        return MeshData.from_manifold(mesh)
    raise TypeError(f"expected a MeshData, FormData, file name or DiscreteManifold, got {type(mesh).__name__}")


def _family_dim(family: str, n: int) -> int:
    if family not in FAMILIES:
        raise ValueError(f"unknown entity family {family!r}; use one of {FAMILIES}")
    k = FAMILIES.index(family)
    return k


def _label_text(kind: str, cell_storage, mesh: MeshData, complex: str) -> str:
    n = mesh.dim
    mask, idx = int(cell_storage[0]), tuple(int(v) for v in cell_storage[1:1 + n])
    if kind == "ijk":
        return "(" + ",".join(str(i) for i in idx) + ")" if n > 1 else str(idx[0])
    if kind == "natural":
        ext = _cells.extent(mesh, mask)
        if any(i < 0 or i >= e for i, e in zip(idx, ext)):
            return "bdry"
        return str(int(np.ravel_multi_index(idx[::-1], ext[::-1])))  # x fastest, as in the file
    return f"{_cells.SLOT_NAMES[n][mask]} " + ("(" + ",".join(str(i) for i in idx) + ")" if n > 1 else str(idx[0]))


def _entities(mesh, complex, family, part, include_half_cells, quadrature):
    k = _family_dim(family, mesh.dim)
    if k > mesh.dim:
        return None
    return _cells.mesh_entities(mesh, complex, k, part, include_half_cells, quadrature)


def _style(base: dict, override: dict | None) -> dict:
    out = dict(base)
    if override:
        out.update(override)
    return out


def plot_mesh(mesh, *, which: str = "both", part: str = "all", include_half_cells: bool = False,
              entities: Sequence[str] = ("vertices", "edges"), quadrature: int | bool = False,
              quadrature_on: Sequence[str] = ("edges",), tangents: bool = False, normals: bool = False,
              labels: str | None = None, labels_on: Sequence[str] = ("vertices",), ax=None, plotter=None,
              primal_style: dict | None = None, dual_style: dict | None = None,
              boundary_style: dict | None = None, arrow_scale: float = 0.3, off_screen: bool = False,
              screenshot: str | None = None):
    """Plot the primal and/or dual mesh: matplotlib in 1D and 2D, pyvista in 3D.

    Parameters
    ----------
    mesh : ~declib.post.hdf5.MeshData, ~declib.post.hdf5.FormData, str or ~declib.manifold.DiscreteManifold
        The mesh, the mesh of a form, a checkpoint file with one mesh, or a
        live manifold.
    which : {"primal", "dual", "both"}, default "both"
        Which complex to draw. In ``"both"`` the dual complex is dashed (in
        1D it is also drawn just below the primal one, so both stay visible).
    part : {"all", "interior", "boundary"}, default "all"
        Interior cells, boundary cells, or both (see
        :func:`~declib.post.cells.mesh_entities`): primal cells lying in a
        boundary plane, and the extended boundary dual cells (plus the dual
        half cells with ``include_half_cells``). A periodic mesh has no
        boundary; ``"boundary"`` then draws nothing and warns.
    include_half_cells : bool, default False
        Count the dual cells crossing a boundary plane as boundary cells.
    entities : sequence of {"vertices", "edges", "faces", "cells"}
        Families of cells to draw; faces are filled lightly, 3-cells are
        drawn only through their faces.
    quadrature : int or False, default False
        Mark the points of the tensor Gauss rule of this polynomial order
        (the rule of the de Rham map: ``max(1, (order + 2) // 2)`` points per
        spanned axis) on the families in ``quadrature_on``; ``True`` means
        order 4, the default of the de Rham map.
    quadrature_on : sequence of str, optional
        Families that get quadrature points; edges by default. Tangents and
        normals add the families they need.
    tangents : bool, default False
        Draw the unit tangent of every edge at its quadrature points (at its
        centre without ``quadrature``), along the edge's inner orientation.
    normals : bool, default False
        Draw the unit normal of every :math:`(n-1)`-cell along its outer
        orientation, the normal of ``FieldKind.N_MINUS_ONE_FORM`` fluxes.
        Extended boundary dual cells use the orientation of the slot that
        stores them (their sorted axes), as the domain form does.
    labels : {"ijk", "natural", "stratum"}, optional
        Label the cells of the families in ``labels_on`` with the element
        index (i, j, k) of the slot that stores them (dual cells: the primal
        cell they cross; extended boundary dual cells: their -1 or N slot),
        the flat index into the stratum's array in the file (x fastest), or
        the DMStag slot name and element index.
    labels_on : sequence of str, optional
        Families to label; vertices by default.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into (1D and 2D).
    plotter : pyvista.Plotter, optional
        Plotter to draw into (3D).
    primal_style, dual_style, boundary_style : dict, optional
        Overrides of the line style (``color``, ``linewidth``, ``linestyle``);
        ``boundary_style`` is applied on top for boundary cells.
    arrow_scale : float, default 0.3
        Length of tangent and normal arrows as a fraction of the smallest
        cell size.
    off_screen, screenshot :
        3D only: render without a window, and save a screenshot to this file.

    Returns
    -------
    matplotlib.axes.Axes or pyvista.Plotter
    """
    m = _as_mesh(mesh)
    if which not in ("primal", "dual", "both"):
        raise ValueError(f"which must be 'primal', 'dual' or 'both', got {which!r}")
    if part == "boundary" and all(m.periodic):
        warnings.warn("a fully periodic mesh has no boundary; nothing to draw", RuntimeWarning, stacklevel=2)
    if labels is not None and labels not in LABEL_KINDS:
        raise ValueError(f"labels must be one of {LABEL_KINDS}, got {labels!r}")
    for fam in (*entities, *quadrature_on, *labels_on):
        _family_dim(fam, m.dim)
    order = 4 if quadrature is True else (None if quadrature is False else int(quadrature))
    complexes = ["primal", "dual"] if which == "both" else [which]
    styles = {
        "primal": _style(dict(color=PRIMAL_COLOR, linewidth=1.4, linestyle="-"), primal_style),
        "dual": _style(dict(color=DUAL_COLOR, linewidth=1.2, linestyle="--" if which == "both" else "-"),
                       dual_style),
    }
    bstyle = _style(dict(linewidth=2.6), boundary_style)
    need_arrows = tangents or normals
    q_on = set(quadrature_on)
    if need_arrows:
        q_on |= {"edges"} if tangents else set()
        if normals:
            q_on.add(FAMILIES[m.dim - 1])
    families = list(dict.fromkeys([*entities, *q_on, *labels_on]))
    data = {}
    for c in complexes:
        for fam in families:
            want_q = fam in q_on and (order is not None or need_arrows)
            e = _entities(m, c, fam, part, include_half_cells, (order if order is not None else 0) if want_q else None)
            if e is not None:
                data[c, fam] = e
    args = dict(m=m, data=data, complexes=complexes, entities=entities, q_on=q_on, order=order,
                tangents=tangents, normals=normals, labels=labels, labels_on=labels_on, styles=styles,
                bstyle=bstyle, arrow_scale=arrow_scale, offset_dual=(which == "both" and m.dim == 1))
    if m.dim <= 2:
        return _plot_mpl(ax=ax, **args)
    return _plot_pv(plotter=plotter, off_screen=off_screen, screenshot=screenshot, **args)


# ---------------------------------------------------------------------------
# matplotlib (1D, 2D)


def _plot_mpl(m, data, complexes, entities, q_on, order, tangents, normals, labels, labels_on, styles, bstyle,
              arrow_scale, offset_dual, ax=None):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 1.8) if m.dim == 1 else (6, 6 * m.lengths[1] / m.lengths[0] + 0.5))
    n = m.dim
    alen = arrow_scale * min(m.spacing)

    def xy(p, c):
        """Points (..., n) to plot coordinates (..., 2)."""
        p = np.asarray(p, dtype=float)
        if n == 2:
            return p
        y = np.full(p.shape[:-1] + (1,), -0.12 * m.lengths[0] if (offset_dual and c == "dual") else 0.0)
        return np.concatenate([p, y], axis=-1)

    for c in complexes:
        st = styles[c]
        for fam in entities:
            e = data.get((c, fam))
            if e is None or len(e["pieces"]) == 0:
                continue
            k = _family_dim(fam, n)
            bnd = np.array([e["kind"][i] == "boundary" for i in e["piece_cell"]], dtype=bool)
            if k == 0:
                for sel, extra in ((~bnd, {}), (bnd, {"s": 40})):
                    if sel.any():
                        P = xy(e["pieces"][sel, 0], c)
                        ax.scatter(P[:, 0], P[:, 1], s=extra.get("s", 18), color=st["color"], zorder=3,
                                   marker="o" if c == "primal" else "s", label=None)
            elif k == 1:
                for sel, extra in ((~bnd, {}), (bnd, bstyle)):
                    if sel.any():
                        segs = xy(e["pieces"][sel][:, [0, 1]], c)
                        s2 = _style(st, extra)
                        ax.add_collection(LineCollection(segs, colors=s2["color"], linewidths=s2["linewidth"],
                                                         linestyles=s2["linestyle"], zorder=2))
            elif k == 2:
                polys = e["pieces"][:, [0, 1, 3, 2]]
                ax.add_collection(PolyCollection(polys, facecolors=st["color"], alpha=0.12, edgecolors="none",
                                                 zorder=1))
        for fam in sorted(q_on):
            e = data.get((c, fam))
            if e is None or "points" not in e:
                continue
            P = xy(e["points"], c)
            if order is not None:
                ax.scatter(P[:, 0], P[:, 1], s=10, marker="x", color=st["color"], zorder=4, linewidths=1)
            for key, on in (("tangents", tangents), ("normals", normals)):
                if on and key in e:
                    V = e[key] * alen
                    V2 = np.zeros((len(V), 2))
                    V2[:, :n] = V
                    ax.quiver(P[:, 0], P[:, 1], V2[:, 0], V2[:, 1], angles="xy", scale_units="xy", scale=1,
                              color=st["color"], width=0.004, zorder=5,
                              alpha=1.0 if key == "tangents" else 0.75)
        if labels:
            for fam in labels_on:
                e = data.get((c, fam))
                if e is None:
                    continue
                if len(e["centers"]) > MAX_LABELS:
                    warnings.warn(f"{len(e['centers'])} labels; showing none", RuntimeWarning, stacklevel=3)
                    continue
                for ctr, stg in zip(e["centers"], e["storage"]):
                    p = xy(_label_position(e, ctr, stg, m), c)
                    ax.annotate(_label_text(labels, stg, m, c), p, fontsize=7, color=st["color"], ha="center",
                                va="bottom", xytext=(0, 3), textcoords="offset points", zorder=6)
    lo = np.asarray(m.origin)
    hi = lo + np.asarray(m.lengths)
    pad = 0.06 * float(np.max(m.lengths))
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    if n == 2:
        ax.set_ylim(lo[1] - pad, hi[1] + pad)
        ax.set_aspect("equal")
        ax.set_ylabel("y")
    else:
        ax.set_ylim(-0.3 * m.lengths[0], 0.2 * m.lengths[0])
        ax.set_yticks([])
    ax.set_xlabel("x")
    return ax


def _label_position(e, center, storage, m):
    """Where to write a label: the cell centre, except for extended boundary dual cells (first piece's centre)."""
    return center


# ---------------------------------------------------------------------------
# pyvista (3D)


def _dashed(segments: np.ndarray, dashes: int = 6) -> np.ndarray:
    """Split segments (m, 2, 3) into ``dashes`` dashes each, leaving gaps (VTK has no dashed lines)."""
    a, b = segments[:, 0], segments[:, 1]
    t = np.linspace(0.0, 1.0, 2 * dashes)
    pts = a[:, None, :] + t[None, :, None] * (b - a)[:, None, :]
    return pts.reshape(-1, dashes, 2, 3).reshape(-1, 2, 3)


def _segments_polydata(segments: np.ndarray):
    import pyvista as pv

    pts = segments.reshape(-1, 3)
    nseg = len(segments)
    lines = np.column_stack([np.full(nseg, 2), 2 * np.arange(nseg), 2 * np.arange(nseg) + 1]).ravel()
    return pv.PolyData(pts, lines=lines)


def _plot_pv(m, data, complexes, entities, q_on, order, tangents, normals, labels, labels_on, styles, bstyle,
             arrow_scale, offset_dual, plotter=None, off_screen=False, screenshot=None):
    import pyvista as pv

    pl = plotter if plotter is not None else pv.Plotter(off_screen=off_screen or screenshot is not None)
    alen = arrow_scale * min(m.spacing)
    for c in complexes:
        st = styles[c]
        for fam in entities:
            e = data.get((c, fam))
            if e is None or len(e["pieces"]) == 0:
                continue
            k = _family_dim(fam, 3)
            bnd = np.array([e["kind"][i] == "boundary" for i in e["piece_cell"]], dtype=bool)
            if k == 0:
                for sel, size in ((~bnd, 8), (bnd, 12)):
                    if sel.any():
                        pl.add_points(e["pieces"][sel, 0], color=st["color"], point_size=size,
                                      render_points_as_spheres=True)
            elif k == 1:
                for sel, extra in ((~bnd, {}), (bnd, bstyle)):
                    if sel.any():
                        segs = e["pieces"][sel][:, [0, 1]]
                        s2 = _style(st, extra)
                        if s2["linestyle"] in ("--", "dashed"):
                            segs = _dashed(segs)
                        pl.add_mesh(_segments_polydata(segs), color=s2["color"], line_width=2 * s2["linewidth"])
            else:
                quads = e["pieces"][:, [0, 1, 3, 2]] if k == 2 else None
                if k == 3:  # draw the six faces of each box
                    p = e["pieces"]
                    faces = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
                    quads = np.concatenate([p[:, f] for f in faces])
                pts = quads.reshape(-1, 3)
                nq = len(quads)
                cells = np.column_stack([np.full(nq, 4), 4 * np.arange(nq)[:, None] + np.arange(4)]).ravel()
                pl.add_mesh(pv.PolyData(pts, faces=cells), color=st["color"], opacity=0.12)
        for fam in sorted(q_on):
            e = data.get((c, fam))
            if e is None or "points" not in e or len(e["points"]) == 0:
                continue
            if order is not None:
                pl.add_points(e["points"], color=st["color"], point_size=5, render_points_as_spheres=True)
            for key, on in (("tangents", tangents), ("normals", normals)):
                if on and key in e:
                    pl.add_arrows(e["points"], e[key], mag=alen, color=st["color"])
        if labels:
            for fam in labels_on:
                e = data.get((c, fam))
                if e is None or len(e["centers"]) == 0:
                    continue
                if len(e["centers"]) > MAX_LABELS:
                    warnings.warn(f"{len(e['centers'])} labels; showing none", RuntimeWarning, stacklevel=3)
                    continue
                text = [_label_text(labels, s, m, c) for s in e["storage"]]
                pl.add_point_labels(e["centers"], text, font_size=10, text_color=st["color"], shape=None,
                                    show_points=False, always_visible=True)
    if plotter is None:
        pl.show_axes()
    if screenshot is not None:
        pl.screenshot(screenshot)
    return pl
