"""Animations of time series for 1D, 2D (matplotlib) and 3D (pyvista) plots."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence

import numpy as np

from declib.post import _common as C
from declib.post.fields import density as _density
from declib.post.fields import magnitude as _magnitude
from declib.post.fields import vector_field
from declib.post.hdf5 import FormData, open_series
from declib.post.plot1d import _draw_1d, plot_1d
from declib.post.plot2d import _draw_scalar_2d, _draw_vector_2d, plot_scalar_2d, plot_vector_2d
from declib.post.plot3d import _draw_scalar_3d, _draw_vector_3d, plot_scalar_3d, plot_vector_3d

_DRAW = {
    plot_1d: _draw_1d,
    plot_scalar_2d: _draw_scalar_2d,
    plot_vector_2d: _draw_vector_2d,
    plot_scalar_3d: _draw_scalar_3d,
    plot_vector_3d: _draw_vector_3d,
}


def _is_vector(d: FormData) -> bool:
    if d.dim == 1:
        return False
    if d.degree == 0:
        return d.bundle_kind in ("trivial", "tangent") and d.bundle_rank == d.dim
    return d.degree in (1, d.dim - 1) and d.degree != d.dim


def default_plot(d: FormData) -> Callable:
    """The plot function :func:`animate` uses for a form: by dimension, and scalar or vector."""
    if d.dim == 1:
        return plot_1d
    if d.dim == 2:
        return plot_vector_2d if _is_vector(d) else plot_scalar_2d
    return plot_vector_3d if _is_vector(d) else plot_scalar_3d


def _plotted(d: FormData, plot, kw) -> np.ndarray:
    """The values a plot colours or draws at the one step of ``d`` (for global colour limits)."""
    comp = kw.get("component")
    if plot in (plot_vector_2d, plot_vector_3d):
        v = vector_field(d, kw.get("kind"), kw.get("location", "cells"))
        return _magnitude(v, 0 if comp is None else comp).array(step=0)
    dd = _density(d) if kw.get("density", True) and d.degree > 0 else d
    vals = [v[0] for v in dd.values.values()]
    a = np.concatenate([x.ravel() if comp is None else x[..., comp].ravel() for x in vals])
    return a


def _limits(series, positions, plot, kw):
    lo, hi = np.inf, -np.inf
    for s in positions:
        a = _plotted(series[s], plot, kw)
        if a.size:
            lo, hi = min(lo, float(np.nanmin(a))), max(hi, float(np.nanmax(a)))
    if not np.isfinite(lo):
        lo, hi = 0.0, 1.0
    return lo, hi


def _title_text(title, t, step, name):
    if callable(title):
        return title(t)
    return title.format(t=t, step=step, name=name)


def animate(path: str | os.PathLike, name: str, output: str | os.PathLike | None = None, *,
            steps: slice | Sequence[int] | None = None, plot: Callable | None = None, fps: int = 10,
            clim: str | tuple[float, float] = "global", title: str | Callable[[float], str] = "{name}, t = {t:.4g}",
            dpi: int = 120, trim_periodic: bool = True, **plot_kwargs):
    """Animate the time series ``name`` of a checkpoint file.

    Steps are read one at a time (:func:`~declib.post.hdf5.open_series`) and
    each frame updates the artists of the first one in place, so long series
    do not need to fit in memory.

    Parameters
    ----------
    path : str or os.PathLike
        Checkpoint file.
    name : str
        A form saved as a time series.
    output : str or os.PathLike, optional
        File to write: ``.gif`` (pillow), ``.mp4`` (ffmpeg; for 3D through
        imageio-ffmpeg). Without it, 1D and 2D animations are returned
        unsaved (``matplotlib.animation.FuncAnimation``, for notebooks:
        ``to_jshtml()``); 3D animations need a file.
    steps : slice or sequence of int, optional
        Steps to show; all by default.
    plot : callable, optional
        :func:`~declib.post.plot1d.plot_1d`,
        :func:`~declib.post.plot2d.plot_scalar_2d`,
        :func:`~declib.post.plot2d.plot_vector_2d`,
        :func:`~declib.post.plot3d.plot_scalar_3d` or
        :func:`~declib.post.plot3d.plot_vector_3d`; by default chosen from the
        dimension and the form (degree-1 and :math:`(n-1)`-forms and vector
        proxies are vectors).
    fps : int, default 10
        Frames per second.
    clim : "global", "per_frame" or tuple of float, default "global"
        Colour limits (the y range in 1D, the arrow scale for arrows):
        fixed to the range over all shown steps (one extra pass over the
        file), recomputed for every frame (1D and 2D only), or given.
    title : str or callable, default "{name}, t = {t:.4g}"
        Frame title: a format string with ``t``, ``step`` and ``name``, or a
        function of the time.
    dpi : int, default 120
        Resolution of 1D and 2D frames.
    trim_periodic : bool, default True
        Passed to the loader.
    **plot_kwargs
        Passed to the plot function (``kind``, ``style``, ``component``,
        ``stride``, ``cmap``...).

    Returns
    -------
    matplotlib.animation.FuncAnimation or str
        The animation (1D and 2D), or the name of the file written.
    """
    series = open_series(path, name, trim_periodic=trim_periodic)
    try:
        first = series.first
        plot = default_plot(first) if plot is None else plot
        if plot not in _DRAW:
            raise TypeError("plot must be one of plot_1d, plot_scalar_2d, plot_vector_2d, plot_scalar_3d, "
                            "plot_vector_3d")
        positions = list(range(len(series)))
        positions = positions[steps] if isinstance(steps, slice) else (positions if steps is None else
                                                                       [int(s) % len(series) for s in steps])
        if not positions:
            raise ValueError("no steps to animate")
        limits = None
        if isinstance(clim, tuple):
            limits = clim
        elif clim == "global":
            limits = _limits(series, positions, plot, plot_kwargs)
        elif clim != "per_frame":
            raise ValueError(f"clim must be 'global', 'per_frame' or a pair of floats, got {clim!r}")
        if first.dim == 3:
            if output is None:
                raise ValueError("3D animations need an output file (.gif or .mp4)")
            return _animate_3d(series, positions, plot, limits, clim, title, fps, os.fspath(output), plot_kwargs)
        return _animate_mpl(series, positions, plot, limits, clim, title, fps, dpi, output, plot_kwargs)
    finally:
        series.close()


def _limit_kwargs(plot, limits, first, kw):
    """Turn colour limits into the plot function's own arguments."""
    out = dict(kw)
    if limits is None:
        return out
    lo, hi = limits
    style = kw.get("style")
    if plot is plot_scalar_2d or (plot is plot_vector_2d and style == "magnitude"):
        out.setdefault("vmin", lo)
        out.setdefault("vmax", hi)
    if plot is plot_vector_2d and style != "magnitude" and "scale" not in kw:
        m = first.mesh
        stride = kw.get("stride") or C.default_stride(m.cells)
        out["scale"] = max(hi, 1e-300) / (0.9 * stride * m.min_spacing())
        out["stride"] = stride
    if plot is plot_scalar_3d or (plot is plot_vector_3d and style == "magnitude"):
        out.setdefault("clim", (lo, hi))
    if plot is plot_vector_3d and style != "magnitude":
        m = first.mesh
        stride = kw.get("stride") or C.default_stride(m.cells, 16)
        out.setdefault("clim", (0.0, hi))
        if "scale" not in kw:
            out["scale"] = 0.9 * stride * m.min_spacing() / max(hi, 1e-300)
        out["stride"] = stride
    return out


def _animate_mpl(series, positions, plot, limits, clim, title, fps, dpi, output, kw):
    import matplotlib.pyplot as plt
    from matplotlib import animation

    first = series[positions[0]]
    args = _limit_kwargs(plot, limits, first, kw)
    ax, update = _DRAW[plot](first, 0, **args)
    fig = ax.figure
    if plot is plot_1d and limits is not None:
        lo, hi = limits
        pad = 0.05 * (hi - lo or 1.0)
        ax.set_ylim(lo - pad, hi + pad)

    def frame(i):
        s = positions[i]
        d = series[s]
        arts = update(d, 0)
        if clim == "per_frame" and plot is plot_1d:
            ax.relim()
            ax.autoscale_view(scalex=False)
        elif clim == "per_frame":
            for a in arts:
                if hasattr(a, "set_clim") and hasattr(a, "get_array") and a.get_array() is not None:
                    v = np.asarray(a.get_array())
                    a.set_clim(np.nanmin(v), np.nanmax(v))
        ax.set_title(_title_text(title, float(d.times[0]), s, d.name))
        return arts

    frame(0)
    anim = animation.FuncAnimation(fig, frame, frames=len(positions), interval=1000 / fps, blit=False)
    if output is None:
        return anim
    out = os.fspath(output)
    ext = os.path.splitext(out)[1].lower()
    if ext == ".gif":
        writer = animation.PillowWriter(fps=fps)
    elif ext in (".mp4", ".m4v", ".mov"):
        writer = animation.FFMpegWriter(fps=fps)
    else:
        raise ValueError(f"unsupported animation format {ext!r}; use .gif or .mp4")
    anim.save(out, writer=writer, dpi=dpi)
    plt.close(fig)
    return out


def _animate_3d(series, positions, plot, limits, clim, title, fps, output, kw):
    first = series[positions[0]]
    args = _limit_kwargs(plot, limits, first, kw)
    pl, update = _DRAW[plot](first, 0, off_screen=True, **args)
    ext = os.path.splitext(output)[1].lower()
    if ext == ".gif":
        pl.open_gif(output, fps=fps)
    elif ext in (".mp4", ".m4v", ".mov"):
        try:
            pl.open_movie(output, framerate=fps)
        except Exception as err:  # pragma: no cover - depends on imageio-ffmpeg
            raise ImportError("3D .mp4 animations need imageio-ffmpeg (pip install imageio-ffmpeg)") from err
    else:
        raise ValueError(f"unsupported animation format {ext!r}; use .gif or .mp4")
    for i, s in enumerate(positions):
        d = first if i == 0 else series[s]
        if i:
            update(d, 0)
        pl.add_text(_title_text(title, float(d.times[0]), s, d.name), name="declib-title", font_size=10)
        pl.write_frame()
    pl.close()
    return output
