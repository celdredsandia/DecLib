"""1D plots of 0-forms and 1-forms with matplotlib."""

from __future__ import annotations

import numpy as np

from declib.post import _common as C
from declib.post.hdf5 import FormData

_HINT = "Use plot_scalar_2d/plot_vector_2d in 2D and plot_scalar_3d/plot_vector_3d in 3D."


def _draw_1d(data: FormData, step: int = -1, *, ax=None, density: bool = True, style: str = "auto",
             component: int | None = None, show_boundary_data: bool = True, **line_kwargs):
    import matplotlib.pyplot as plt

    C.require(data, 1, (0, 1), "plot_1d", _HINT)
    if style not in ("auto", "line", "stairs", "points"):
        raise ValueError(f"style must be 'auto', 'line', 'stairs' or 'points', got {style!r}")
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3.5))
    m = data.mesh
    comps = [component] if component is not None or data.bundle_rank == 1 else list(range(data.bundle_rank))
    if style == "auto":
        style = "line" if data.degree == 0 else "stairs"
    artists = []

    def values(d, s, c):
        return C.scalar_values(d, s, c if d.bundle_rank > 1 else None, density)

    for c in comps:
        stratum, v = values(data, step, c)
        label = data.name if len(comps) == 1 else f"{data.name}_{c}"
        kw = dict(label=label)
        kw.update(line_kwargs)
        x = data.coordinates(stratum)[0]
        if style == "points":
            (art,) = ax.plot(x, v, "o", **kw)
            kind = ("points", None)
        elif style == "line":
            if stratum == "vertex":
                v2, (x2,) = C.close_periodic(v, [x], m, 0)
                kind = ("line_vertex", None)
            else:  # values at element centres: extend to the domain ends
                x2, v2 = _extend_centres(x, v, m)
                kind = ("line_centre", None)
            # The ends added to element-centre values are not data: no markers there.
            marks = slice(1, -1) if kind[0] == "line_centre" else None
            (art,) = ax.plot(x2, v2, marker="o", markersize=3, markevery=marks, **kw)
        else:
            if stratum == "element":  # values on primal edges
                edges = _physical(m, C.flat_edges(m, 0, "primal"))
                v2 = v
                kind = ("stairs_primal", edges)
            else:  # values on dual edges around the vertices
                edges = _physical(m, C.flat_edges(m, 0, "dual"))
                v2 = C.wrap_dual(v, m, [0])
                kind = ("stairs_dual", edges)
            art = ax.stairs(v2, edges, **kw)
        artists.append((art, kind, c))
    bnd_art = None
    if show_boundary_data and data.boundary is not None and len(data.boundary.cells):
        xb = data.boundary.coordinates()[:, 0]
        vb = data.boundary.values[step, :, comps[0] if comps[0] is not None else 0]
        bnd_art = ax.plot(xb, vb, "s", color="0.2", label=f"{data.name} boundary data")[0]
    ax.set_xlabel("x")
    lo, hi = m.bounds()
    ax.set_xlim(lo[0], hi[0])
    if len(comps) > 1 or bnd_art is not None:
        ax.legend()
    if data.times is not None:
        ax.set_title(f"{data.name}, t = {data.times[step]:.4g}")

    def update(d: FormData, s: int = -1):
        for art, (kind, edges), c in artists:
            _, v = values(d, s, c)
            if kind == "points":
                art.set_ydata(v)
            elif kind == "line_vertex":
                art.set_ydata(C.close_periodic(v, [d.coordinates("vertex")[0]], m, 0)[0])
            elif kind == "line_centre":
                art.set_ydata(_extend_centres(d.coordinates("element")[0], v, m)[1])
            elif kind == "stairs_primal":
                art.set_data(v)
            else:
                art.set_data(C.wrap_dual(v, m, [0]))
        if bnd_art is not None and d.boundary is not None:
            bnd_art.set_ydata(d.boundary.values[s, :, comps[0] if comps[0] is not None else 0])
        return [a for a, _, _ in artists] + ([bnd_art] if bnd_art is not None else [])

    return ax, update


def _physical(m, xi: np.ndarray) -> np.ndarray:
    """Physical positions of reference positions along the axis of a 1D mesh."""
    return m.map(np.asarray(xi, dtype=float)[:, None])[:, 0]


def _extend_centres(x: np.ndarray, v: np.ndarray, m):
    """Values at element centres extended to x_0 and x_N (periodic: the average across the seam; else constant)."""
    o, L = _physical(m, np.array([m.origin[0], m.origin[0] + m.lengths[0]]))
    L = L - o
    if m.periodic[0]:
        e = 0.5 * (v[0] + v[-1])
        return np.concatenate([[o], x, [o + L]]), np.concatenate([[e], v, [e]])
    return np.concatenate([[o], x, [o + L]]), np.concatenate([[v[0]], v, [v[-1]]])


def plot_1d(data: FormData, step: int = -1, *, ax=None, density: bool = True, style: str = "auto",
            component: int | None = None, show_boundary_data: bool = True, **line_kwargs):
    """Plot a 0-form or a 1-form on a 1D mesh with matplotlib.

    Parameters
    ----------
    data : ~declib.post.hdf5.FormData
        A 0-form or 1-form on a 1D mesh, primal- or dual-hosted.
    step : int, default -1
        Position among the steps held.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into.
    density : bool, default True
        Plot 1-forms as densities (value over cell length; dual half cells
        at a bounded end are half as long) instead of raw cochain values.
    style : {"auto", "line", "stairs", "points"}, default "auto"
        ``"line"`` joins point values (0-forms: at the vertices, or at the
        element centres extended to both ends); ``"stairs"`` draws one
        constant per cell (1-forms: primal edges, or dual edges with half
        cells at the ends); ``"points"`` marks every value at its point.
        ``"auto"`` is ``"line"`` for 0-forms and ``"stairs"`` for 1-forms. On
        a periodic axis lines and stairs cover the whole domain.
    component : int, optional
        Fiber component; all components are drawn (one line each) by default.
    show_boundary_data : bool, default True
        Mark natural boundary data (``load_form(..., boundary_data=True)``)
        at the domain ends.
    **line_kwargs
        Passed to matplotlib (``color``, ``linewidth``, ``label``...).

    Returns
    -------
    matplotlib.axes.Axes

    Raises
    ------
    TypeError
        For forms that are not 0- or 1-forms on a 1D mesh.
    """
    return _draw_1d(data, step, ax=ax, density=density, style=style, component=component,
                    show_boundary_data=show_boundary_data, **line_kwargs)[0]
