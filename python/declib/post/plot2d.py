"""2D plots with matplotlib: scalars (0- and 2-forms) and vectors (1-forms and (n-1)-forms)."""

from __future__ import annotations

import numpy as np

from declib.post import _common as C
from declib.post.fields import magnitude as _magnitude
from declib.post.fields import vector_components, vector_field
from declib.post.hdf5 import FormData

_SCALAR_HINT = ("Degree-1 forms are vectors: use plot_vector_2d. Use plot_1d in 1D and "
                "plot_scalar_3d/plot_vector_3d in 3D.")
_VECTOR_HINT = "0- and 2-forms are scalars: use plot_scalar_2d. Use plot_1d in 1D and plot_vector_3d in 3D."


def _new_ax(m):
    import matplotlib.pyplot as plt

    lo, hi = m.bounds()
    _, ax = plt.subplots(figsize=(6.4, 6.4 * (hi[1] - lo[1]) / (hi[0] - lo[0]) + 0.6))
    return ax


def _finish(ax, m, data, step):
    lo, hi = m.bounds()
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    if data.times is not None:
        ax.set_title(f"{data.name}, t = {data.times[step]:.4g}")


class _ScalarField:
    """A pcolormesh or contourf of point/cell values on a 2D mesh, updatable in place."""

    def __init__(self, ax, data: FormData, stratum: str, v: np.ndarray, style: str, vmin, vmax, cmap, **kw):
        self.ax, self.m, self.style, self.kw = ax, data.mesh, style, dict(cmap=cmap, **kw)
        self.stratum = stratum
        self.where = self._where(data, stratum)
        self.vmin, self.vmax = vmin, vmax
        self.artist = self._draw(data, v)

    @staticmethod
    def _where(data, stratum):
        if stratum == "element":
            return "primal_cells"  # one value per primal element
        if data.degree == 0 and data.complex == "primal" or data.degree == 0 and stratum == "vertex":
            return "vertices"  # point values at the vertices
        return "dual_cells"  # one value per dual cell around a vertex (dual 2-forms)

    def _grid(self, data, v):
        m = self.m
        if self.style == "contourf":
            x = data.coordinates(self.stratum)
            v, x = C.close_periodic(v, list(x), m, C.stratum_mask(data, self.stratum))
            return x[0], x[1], v
        if self.where == "primal_cells":
            ex, ey = (C.flat_edges(m, a, "primal") for a in range(2))
        elif self.where == "dual_cells":
            ex, ey = (C.flat_edges(m, a, "dual") for a in range(2))
            v = C.wrap_dual(v, m, [0, 1])
        else:
            x = data.coordinates(self.stratum)
            v, x = C.close_periodic(v, list(x), m, 0)
            return x[0], x[1], v
        X, Y = m.map_arrays(*np.meshgrid(ex, ey, indexing="ij"))
        return X, Y, v

    def _draw(self, data, v):
        X, Y, V = self._grid(data, v)
        vmin = np.nanmin(V) if self.vmin is None else self.vmin
        vmax = np.nanmax(V) if self.vmax is None else self.vmax
        if vmax <= vmin:
            vmax = vmin + (abs(vmin) if vmin else 1.0) * 1e-12 + 1e-300
        if self.style == "contourf":
            levels = self.kw.pop("levels", 21)
            self.levels = np.linspace(vmin, vmax, int(levels)) if np.ndim(levels) == 0 else np.asarray(levels)
            levels = self.levels
            return self.ax.contourf(X, Y, V, levels=levels, extend="both", **self.kw)
        shading = "gouraud" if self.where == "vertices" else "flat"
        return self.ax.pcolormesh(X, Y, V, shading=shading, vmin=vmin, vmax=vmax, **self.kw)

    def update(self, data, v):
        if self.style == "contourf":
            self.artist.remove()
            X, Y, V = self._grid(data, v)
            self.artist = self.ax.contourf(X, Y, V, levels=self.levels, extend="both", **self.kw)
        else:
            _, _, V = self._grid(data, v)
            self.artist.set_array(V.ravel())
        return self.artist


def _draw_scalar_2d(data: FormData, step: int = -1, *, ax=None, density: bool = True, style: str = "pcolormesh",
                    component: int | None = None, vmin=None, vmax=None, cmap: str = "viridis",
                    colorbar: bool = True, **kwargs):
    C.require(data, 2, (0, 2), "plot_scalar_2d", _SCALAR_HINT)
    if style not in ("pcolormesh", "contourf"):
        raise ValueError(f"style must be 'pcolormesh' or 'contourf', got {style!r}")
    ax = ax if ax is not None else _new_ax(data.mesh)
    stratum, v = C.scalar_values(data, step, component, density)
    field = _ScalarField(ax, data, stratum, v, style, vmin, vmax, cmap, **kwargs)
    if colorbar:
        ax.figure.colorbar(field.artist, ax=ax, label=data.name)
    _finish(ax, data.mesh, data, step)

    def update(d: FormData, s: int = -1):
        _, w = C.scalar_values(d, s, component, density)
        return [field.update(d, w)]

    return ax, update


def plot_scalar_2d(data: FormData, step: int = -1, *, ax=None, density: bool = True, style: str = "pcolormesh",
                   component: int | None = None, vmin: float | None = None, vmax: float | None = None,
                   cmap: str = "viridis", colorbar: bool = True, **kwargs):
    """Plot a 0-form or a 2-form on a 2D mesh with matplotlib.

    Where the values go:

    - a primal 0-form (vertex values) is shaded smoothly between the
      vertices (``pcolormesh(shading="gouraud")``);
    - a dual 0-form (element-centre values) and a primal 2-form fill the
      primal elements;
    - a dual 2-form fills the dual cells around the vertices, half and
      quarter cells at a bounded edge included.

    On a periodic axis the plot covers the whole domain (plane 0 is repeated
    at the far end, or the dual cell around plane 0 is drawn as its two end
    halves).

    Parameters
    ----------
    data : ~declib.post.hdf5.FormData
        A 0-form or 2-form on a 2D mesh, or any scalar 0-form (such as a
        magnitude from :func:`~declib.post.fields.magnitude`).
    step : int, default -1
        Position among the steps held.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into.
    density : bool, default True
        Plot 2-forms as densities (value over cell area) instead of raw
        cochain values.
    style : {"pcolormesh", "contourf"}, default "pcolormesh"
        Cells (shows the cell structure), or filled contours through the
        points that represent the values (``levels`` sets their number or
        values).
    component : int, optional
        Fiber component; required when the fiber rank is above 1.
    vmin, vmax : float, optional
        Colour limits; default to the data range at ``step``.
    cmap : str, default "viridis"
        Colormap.
    colorbar : bool, default True
        Add a colour bar.
    **kwargs
        Passed to ``pcolormesh`` or ``contourf``.

    Returns
    -------
    matplotlib.axes.Axes
    """
    return _draw_scalar_2d(data, step, ax=ax, density=density, style=style, component=component, vmin=vmin,
                           vmax=vmax, cmap=cmap, colorbar=colorbar, **kwargs)[0]


def _arrow_scale(mag_max: float, stride: int, h: float) -> float:
    """matplotlib quiver ``scale`` (data units per arrow unit) so the longest arrow is 0.9 * stride * h."""
    return max(mag_max, 1e-300) / (0.9 * stride * h)


def _draw_vector_2d(data: FormData, step: int = -1, *, kind: str | None = None, style: str = "quiver",
                    location: str = "cells", ax=None, stride: int | None = None, arrows: bool = False,
                    scale: float | None = None, component: int | None = None, cmap: str = "viridis",
                    colorbar: bool = True, vmin=None, vmax=None, **kwargs):
    if not (data.degree == 0 and data.bundle_rank % 2 == 0):
        C.require(data, 2, (1,), "plot_vector_2d", _VECTOR_HINT)
    elif data.dim != 2:
        raise TypeError(f"plot_vector_2d plots 2D fields; {data.name!r} is on a {data.dim}D mesh. {_VECTOR_HINT}")
    if style not in ("quiver", "magnitude"):
        raise ValueError(f"style must be 'quiver' or 'magnitude', got {style!r}")
    fc = 0 if component is None else component
    ax = ax if ax is not None else _new_ax(data.mesh)
    m = data.mesh
    v = vector_field(data, kind, location)
    (stratum,) = v.values
    stride = C.default_stride(m.cells) if stride is None else int(stride)
    h = m.min_spacing()
    X, Y = v.coordinates(stratum)
    sl = (slice(None, None, stride), slice(None, None, stride))
    artists = {}
    mag = _magnitude(v, fc)
    if style == "magnitude":
        sname, mv = C.scalar_values(mag, step, None, False)
        field = _ScalarField(ax, mag, sname, mv, "pcolormesh", vmin, vmax, cmap, **kwargs)
        artists["field"] = field
        if colorbar:
            ax.figure.colorbar(field.artist, ax=ax, label=f"|{data.name}|")
    if style == "quiver" or arrows:
        U, V = vector_components(v, step, fc)
        if style == "magnitude":  # unit arrows show the direction over the colours
            n = np.hypot(U, V)
            n[n == 0] = 1.0
            U, V = U / n, V / n
            sc = 1.0 / (0.8 * stride * h) if scale is None else scale
            q = ax.quiver(X[sl], Y[sl], U[sl], V[sl], angles="xy", scale_units="xy", scale=sc, color="white",
                          width=0.003)
        else:
            sc = _arrow_scale(float(np.max(np.hypot(U, V))), stride, h) if scale is None else scale
            q = ax.quiver(X[sl], Y[sl], U[sl], V[sl], angles="xy", scale_units="xy", scale=sc,
                          **{"width": 0.003, **kwargs})
        artists["quiver"] = q
    _finish(ax, m, data, step)

    def update(d: FormData, s: int = -1):
        w = vector_field(d, kind, location)
        out = []
        if "field" in artists:
            out.append(artists["field"].update(_magnitude(w, fc), C.scalar_values(_magnitude(w, fc), s, None,
                                                                                  False)[1]))
        if "quiver" in artists:
            U, V = vector_components(w, s, fc)
            if style == "magnitude":
                n = np.hypot(U, V)
                n[n == 0] = 1.0
                U, V = U / n, V / n
            artists["quiver"].set_UVC(U[sl], V[sl])
            out.append(artists["quiver"])
        return out

    return ax, update


def plot_vector_2d(data: FormData, step: int = -1, *, kind: str | None = None, style: str = "quiver",
                   location: str = "cells", ax=None, stride: int | None = None, arrows: bool = False,
                   scale: float | None = None, component: int | None = None, cmap: str = "viridis",
                   colorbar: bool = True, vmin: float | None = None, vmax: float | None = None, **kwargs):
    """Plot a vector field on a 2D mesh: a degree-1 form or a saved vector proxy.

    The vectors are :func:`~declib.post.fields.proxy` values of the cochain
    (the same as :cpp:class:`declib::ProxyReconstruction`), or the values of a
    saved proxy (a 0-form with fiber rank 2) at the points it is stored at.

    Parameters
    ----------
    data : ~declib.post.hdf5.FormData
        A degree-1 form on a 2D mesh, or a vector proxy.
    step : int, default -1
        Position among the steps held.
    kind : {"one_form", "n_minus_one_form"}, optional
        How to read a degree-1 cochain: the vector :math:`u` of
        :math:`u^\\flat` (line integrals along edges) or the flux vector
        :math:`F` of :math:`i_F \\mathrm{vol}` (fluxes across edges).
        Required for a cochain, since both readings exist in 2D; ignored for
        a saved proxy.
    style : {"quiver", "magnitude"}, default "quiver"
        Arrows, or a colour plot of :math:`|v|` (filling the primal elements
        for values at the element centres, shaded between vertices for
        values at the vertices).
    location : {"cells", "vertices"}, default "cells"
        Where to reconstruct a cochain: element centres or vertices.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into.
    stride : int, optional
        Draw every ``stride``-th arrow along each axis; by default about 32
        arrows per axis.
    arrows : bool, default False
        With ``style="magnitude"``, also draw unit arrows showing the
        direction.
    scale : float, optional
        matplotlib quiver ``scale`` (vector units per unit of arrow length in
        data coordinates). By default the longest arrow is 0.9 of the arrow
        spacing; pass the same value to several plots to compare them.
    component : int, optional
        Fiber component for vector fields with a fiber (rank :math:`2r`).
    cmap : str, default "viridis"
        Colormap of the magnitude plot.
    colorbar : bool, default True
        Add a colour bar to the magnitude plot.
    vmin, vmax : float, optional
        Colour limits of the magnitude plot.
    **kwargs
        Passed to ``quiver`` (quiver style) or ``pcolormesh`` (magnitude).

    Returns
    -------
    matplotlib.axes.Axes
    """
    return _draw_vector_2d(data, step, kind=kind, style=style, location=location, ax=ax, stride=stride,
                           arrows=arrows, scale=scale, component=component, cmap=cmap, colorbar=colorbar,
                           vmin=vmin, vmax=vmax, **kwargs)[0]
