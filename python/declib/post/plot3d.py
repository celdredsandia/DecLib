"""3D plots with pyvista: scalars (0- and 3-forms) and vectors (1- and 2-forms)."""

from __future__ import annotations

import numpy as np

from declib.post import _common as C
from declib.post.fields import magnitude as _magnitude
from declib.post.fields import vector_components, vector_field
from declib.post.hdf5 import FormData, MeshData

_SCALAR_HINT = "1- and 2-forms are vectors: use plot_vector_3d. Use plot_1d in 1D and plot_scalar_2d in 2D."
_VECTOR_HINT = "0- and 3-forms are scalars: use plot_scalar_3d. Use plot_1d in 1D and plot_vector_2d in 2D."
SCALAR_STYLES = ("slices", "volume", "isosurface", "clip")


def _pv():
    try:
        import pyvista as pv
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ImportError("3D plots need pyvista (pip install pyvista)") from err
    return pv


def keep(pl, *objs) -> None:
    """Keep the datasets drawn by ``pl`` alive as long as the plotter.

    A filter output drawn by a plotter is emptied once the Python objects of
    its pipeline are garbage collected, which happens when a plot function
    returns; the plotter holds them instead.
    """
    pl.__dict__.setdefault("_declib_keep", []).extend(objs)


def image_grid(mesh: MeshData):
    """A pyvista grid with the mesh's vertices as points and elements as cells.

    A ``pyvista.ImageData`` when every axis has uniform primal cells, a
    ``pyvista.RectilinearGrid`` otherwise, and a ``pyvista.StructuredGrid``
    of the mapped vertices on a mapped mesh; all take point and cell data in
    the same (x fastest) order.
    """
    pv = _pv()
    if mesh.mapped:
        grids = np.meshgrid(*(mesh.vertex_coordinates(a) for a in range(mesh.dim)), indexing="ij")
        return pv.StructuredGrid(*mesh.map_arrays(*grids))
    if any(mesh.dual_uniform(a) for a in range(mesh.dim)):
        return pv.RectilinearGrid(*(mesh.vertex_coordinates(a) for a in range(mesh.dim)))
    return pv.ImageData(dimensions=tuple(N + 1 for N in mesh.cells), spacing=mesh.spacing, origin=mesh.origin)


def _to_grid(grid, data: FormData, stratum: str, v: np.ndarray, name: str):
    """Store values on the grid: vertex values as point data (periodic planes repeated), element values as cell data."""
    m = data.mesh
    if stratum == "vertex":
        grid.point_data[name] = np.asarray(_close(v, m)).ravel(order="F")
        return "point"
    if stratum == "element":
        grid.cell_data[name] = np.asarray(v).ravel(order="F")
        return "cell"
    raise TypeError(f"stratum {stratum!r} is neither vertices nor elements")


def _close(v: np.ndarray, m: MeshData) -> np.ndarray:
    for a in range(m.dim):
        if m.periodic[a]:
            v = np.concatenate([v, np.take(v, [0], axis=a)], axis=a)
    return v


def _point_grid(grid, name: str, assoc: str):
    """The grid with ``name`` as point data (cell data is averaged to the points), for volume and contour filters."""
    if assoc == "point":
        return grid
    return grid.cell_data_to_point_data(pass_cell_data=True)


def _assign(dst, src) -> None:
    """Copy ``src`` into the drawn dataset ``dst`` (block by block for the slices' MultiBlock)."""
    if dst is src:  # volume rendering of point data draws the grid itself
        return
    if hasattr(dst, "copy_from"):
        dst.copy_from(src)
    else:
        for i in range(dst.n_blocks):
            _assign(dst[i], src[i])


class _ScalarView:
    """A scalar field on an ImageData drawn with one of the scalar styles, updatable in place."""

    def __init__(self, pl, data, stratum, v, name, style, slices, levels, clim, cmap, show_mesh, **kw):
        self.pl, self.style, self.name, self.slices, self.levels = pl, style, name, slices, levels
        self.grid = image_grid(data.mesh)
        self.stratum = stratum
        self.assoc = _to_grid(self.grid, data, stratum, v, name)
        self.clim = clim if clim is not None else (float(np.nanmin(v)), float(np.nanmax(v)))
        if self.clim[1] <= self.clim[0]:
            self.clim = (self.clim[0], self.clim[0] + max(abs(self.clim[0]), 1.0) * 1e-12)
        self.shown = self._filtered()
        keep(pl, self)
        args = dict(scalars=name, clim=self.clim, cmap=cmap, scalar_bar_args={"title": name})
        args.update(kw)
        if style == "volume":
            self.actor = pl.add_volume(self.shown, **{k: v for k, v in args.items()})
        else:
            self.actor = pl.add_mesh(self.shown, **args)
        if show_mesh:
            outline, edges = self.grid.outline(), self.grid.extract_all_edges()
            pl.add_mesh(outline, color="black")
            pl.add_mesh(edges, color="gray", opacity=0.15)
            keep(pl, outline, edges)

    def _filtered(self):
        g = self.grid
        if self.style == "slices":
            c = g.center if self.slices is None else self.slices
            return g.slice_orthogonal(x=c[0], y=c[1], z=c[2])
        if self.style == "clip":
            return g.clip(normal="-x", origin=g.center if self.slices is None else self.slices)
        pg = _point_grid(g, self.name, self.assoc)
        self._source = pg  # the filter input must outlive the drawn output (see keep)
        if self.style == "volume":
            return pg
        levels = self.levels if self.levels is not None else 7
        if np.ndim(levels) == 0:
            lo, hi = self.clim
            levels = np.linspace(lo, hi, int(levels) + 2)[1:-1]
        return pg.contour(isosurfaces=list(levels), scalars=self.name)

    def update(self, data, v):
        _to_grid(self.grid, data, self.stratum, v, self.name)
        _assign(self.shown, self._filtered())


def _scalar_args(data, step, component, density):
    stratum, v = C.scalar_values(data, step, component, density)
    return stratum, v


def _plotter(plotter, off_screen, screenshot):
    pv = _pv()
    return plotter if plotter is not None else pv.Plotter(off_screen=off_screen or screenshot is not None)


def _draw_scalar_3d(data: FormData, step: int = -1, *, plotter=None, density: bool = True, style: str = "slices",
                    slices=None, levels=None, component=None, clim=None, cmap: str = "viridis",
                    show_mesh: bool = False, off_screen: bool = False, screenshot: str | None = None, **kwargs):
    C.require(data, 3, (0, 3), "plot_scalar_3d", _SCALAR_HINT)
    if style not in SCALAR_STYLES:
        raise ValueError(f"style must be one of {SCALAR_STYLES}, got {style!r}")
    pl = _plotter(plotter, off_screen, screenshot)
    stratum, v = _scalar_args(data, step, component, density)
    view = _ScalarView(pl, data, stratum, v, data.name, style, slices, levels, clim, cmap, show_mesh, **kwargs)
    _decorate(pl, data, step, plotter is None)
    if screenshot is not None:
        pl.screenshot(screenshot)

    def update(d: FormData, s: int = -1):
        view.update(d, _scalar_args(d, s, component, density)[1])
        _title(pl, d, s)

    return pl, update


def _title(pl, data, step):
    if data.times is not None:
        pl.add_text(f"{data.name}, t = {data.times[step]:.4g}", name="declib-title", font_size=10)


def _decorate(pl, data, step, fresh):
    _title(pl, data, step)
    if fresh:
        pl.show_axes()


def plot_scalar_3d(data: FormData, step: int = -1, *, plotter=None, density: bool = True, style: str = "slices",
                   slices: tuple[float, float, float] | None = None, levels=None, component: int | None = None,
                   clim: tuple[float, float] | None = None, cmap: str = "viridis", show_mesh: bool = False,
                   off_screen: bool = False, screenshot: str | None = None, **kwargs):
    """Plot a 0-form or a 3-form on a 3D mesh with pyvista.

    The mesh becomes a ``pyvista.ImageData`` whose points are the vertices
    and whose cells are the elements. Vertex values (primal 0-forms, dual
    3-forms) are point data, with plane 0 repeated on periodic axes;
    element values (dual 0-forms, primal 3-forms) are cell data.

    Parameters
    ----------
    data : ~declib.post.hdf5.FormData
        A 0-form or 3-form on a 3D mesh, or any scalar 0-form.
    step : int, default -1
        Position among the steps held.
    plotter : pyvista.Plotter, optional
        Plotter to draw into.
    density : bool, default True
        Plot 3-forms as densities (value over cell volume).
    style : {"slices", "volume", "isosurface", "clip"}, default "slices"
        Three orthogonal slices through ``slices`` (the centre by default),
        volume rendering, isosurfaces at ``levels``, or the half of the
        domain on the high-x side of ``slices``. Volume rendering and
        isosurfaces use point data; cell data is averaged to the points.
    slices : tuple of float, optional
        Point the slices (or the clip plane) go through.
    levels : int or sequence of float, optional
        Isosurface values, or their number (evenly spaced inside the colour
        limits; 7 by default).
    component : int, optional
        Fiber component; required when the fiber rank is above 1.
    clim : tuple of float, optional
        Colour limits; default to the data range at ``step``.
    cmap : str, default "viridis"
        Colormap.
    show_mesh : bool, default False
        Also draw the domain outline and, faintly, the primal edges.
    off_screen : bool, default False
        Render without a window.
    screenshot : str, optional
        Save a screenshot to this file (implies ``off_screen``).
    **kwargs
        Passed to ``Plotter.add_mesh`` (or ``add_volume``).

    Returns
    -------
    pyvista.Plotter
    """
    return _draw_scalar_3d(data, step, plotter=plotter, density=density, style=style, slices=slices, levels=levels,
                           component=component, clim=clim, cmap=cmap, show_mesh=show_mesh, off_screen=off_screen,
                           screenshot=screenshot, **kwargs)[0]


def _glyph_source(v: FormData, step: int, fc: int, stride: int):
    pv = _pv()
    (stratum,) = v.values
    X = v.coordinates(stratum)
    sl = (slice(None, None, stride),) * 3
    pts = np.column_stack([x[sl].ravel() for x in X])
    comps = vector_components(v, step, fc)
    vec = np.column_stack([c[sl].ravel() for c in comps])
    cloud = pv.PolyData(pts)
    cloud["vectors"] = vec
    cloud["magnitude"] = np.linalg.norm(vec, axis=1)
    return cloud, sl


def _draw_vector_3d(data: FormData, step: int = -1, *, kind=None, style: str = "glyphs", location: str = "cells",
                    plotter=None, stride=None, scale=None, magnitude_style: str = "slices", component=None,
                    clim=None, cmap: str = "viridis", off_screen: bool = False, screenshot=None, **kwargs):
    if not (data.degree == 0 and data.bundle_rank % 3 == 0):
        C.require(data, 3, (1, 2), "plot_vector_3d", _VECTOR_HINT)
    elif data.dim != 3:
        raise TypeError(f"plot_vector_3d plots 3D fields; {data.name!r} is on a {data.dim}D mesh. {_VECTOR_HINT}")
    if style not in ("glyphs", "magnitude"):
        raise ValueError(f"style must be 'glyphs' or 'magnitude', got {style!r}")
    pl = _plotter(plotter, off_screen, screenshot)
    m = data.mesh
    fc = 0 if component is None else component
    v = vector_field(data, kind, location)
    if style == "magnitude":
        mag = _magnitude(v, fc)
        stratum, mv = C.scalar_values(mag, step, None, False)
        view = _ScalarView(pl, mag, stratum, mv, f"|{data.name}|", magnitude_style, None, None, clim, cmap, False,
                           **kwargs)

        def update(d: FormData, s: int = -1):
            mg = _magnitude(vector_field(d, kind, location), fc)
            view.update(mg, C.scalar_values(mg, s, None, False)[1])
            _title(pl, d, s)
    else:
        stride = C.default_stride(m.cells, 16) if stride is None else int(stride)
        cloud, sl = _glyph_source(v, step, fc, stride)
        h = m.min_spacing()
        vmax = float(cloud["magnitude"].max()) or 1.0
        factor = (0.9 * stride * h / vmax) if scale is None else scale
        glyphs = cloud.glyph(orient="vectors", scale="magnitude", factor=factor)
        lim = clim if clim is not None else (0.0, vmax)
        pl.add_mesh(glyphs, scalars="magnitude", clim=lim, cmap=cmap,
                    scalar_bar_args={"title": f"|{data.name}|"}, **kwargs)
        outline = image_grid(m).outline()
        pl.add_mesh(outline, color="black")
        keep(pl, cloud, glyphs, outline)

        def update(d: FormData, s: int = -1):
            c2, _ = _glyph_source(vector_field(d, kind, location), s, fc, stride)
            glyphs.copy_from(c2.glyph(orient="vectors", scale="magnitude", factor=factor))
            _title(pl, d, s)

    _decorate(pl, data, step, plotter is None)
    if screenshot is not None:
        pl.screenshot(screenshot)
    return pl, update


def plot_vector_3d(data: FormData, step: int = -1, *, kind: str | None = None, style: str = "glyphs",
                   location: str = "cells", plotter=None, stride: int | None = None, scale: float | None = None,
                   magnitude_style: str = "slices", component: int | None = None,
                   clim: tuple[float, float] | None = None, cmap: str = "viridis", off_screen: bool = False,
                   screenshot: str | None = None, **kwargs):
    """Plot a vector field on a 3D mesh with pyvista: a 1-form, a 2-form, or a saved vector proxy.

    The vectors are :func:`~declib.post.fields.proxy` values of the cochain
    (as :cpp:class:`declib::ProxyReconstruction`): the vector :math:`u` of a
    1-form :math:`u^\\flat`, or the flux vector :math:`F` of a 2-form
    :math:`i_F \\mathrm{vol}`; a saved proxy (a 0-form with fiber rank 3) is
    used as it is.

    Parameters
    ----------
    data : ~declib.post.hdf5.FormData
        A 1-form or 2-form on a 3D mesh, or a vector proxy.
    step : int, default -1
        Position among the steps held.
    kind : {"one_form", "n_minus_one_form", "components"}, optional
        Reading of the cochain; defaults to the degree's natural one.
    style : {"glyphs", "magnitude"}, default "glyphs"
        Arrows scaled and coloured by magnitude, or a scalar plot of
        :math:`|v|` drawn with ``magnitude_style``.
    location : {"cells", "vertices"}, default "cells"
        Where to reconstruct a cochain.
    plotter : pyvista.Plotter, optional
        Plotter to draw into.
    stride : int, optional
        Draw every ``stride``-th arrow along each axis; by default about 16
        arrows per axis.
    scale : float, optional
        Arrow length per unit of magnitude; by default the longest arrow is
        0.9 of the arrow spacing.
    magnitude_style : {"slices", "volume", "isosurface", "clip"}, default "slices"
        How ``style="magnitude"`` draws :math:`|v|` (see :func:`plot_scalar_3d`).
    component : int, optional
        Fiber component for vector fields with a fiber.
    clim : tuple of float, optional
        Colour limits.
    cmap : str, default "viridis"
        Colormap.
    off_screen : bool, default False
        Render without a window.
    screenshot : str, optional
        Save a screenshot to this file (implies ``off_screen``).
    **kwargs
        Passed to ``Plotter.add_mesh``.

    Returns
    -------
    pyvista.Plotter
    """
    return _draw_vector_3d(data, step, kind=kind, style=style, location=location, plotter=plotter, stride=stride,
                           scale=scale, magnitude_style=magnitude_style, component=component, clim=clim, cmap=cmap,
                           off_screen=off_screen, screenshot=screenshot, **kwargs)[0]
