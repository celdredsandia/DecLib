"""Plan: Python plotting and analysis helpers for DecLib++ (``declib.post``).

This file is a plan, not code to import. It describes the package, its
public functions (as stubs with their intended signatures and docstrings),
how each one maps DecLib++'s storage onto plots, how it is tested and
documented, and the questions left open. When the work is done, this file is
deleted and the matching item of ``TODO.md`` (*Datasets without the repeated
periodic plane, and post-processing tools*) is updated.

Scope, as requested:

1. A loader that reads a form saved in a ``CheckpointFile`` into NumPy
   arrays and trims the repeated plane on periodic axes.
2. 1D plots (0- and 1-forms) with matplotlib.
3. 2D plots of scalars (0- and 2-forms) and vectors (1- and (n-1)-forms)
   with matplotlib; vectors as a quiver plot and as a colour plot of the
   magnitude.
4. 3D plots of scalars (0- and 3-forms) and vectors (1- and 2-forms) with
   pyvista; vectors as glyphs (quiver) and as a colour plot of the magnitude.
5. Animations of all of the above for time series.
6. Mesh plots in 1D and 2D (matplotlib) and 3D (pyvista): primal, dual, or
   both overlaid (dual dashed); interior and boundary pieces separately;
   optional quadrature points, edge tangents and face normals at those
   points, and index labels.

Contents
--------
A. Package layout and dependencies
B. What the files contain (facts the loader relies on)
C. Loading: ``FormData`` and ``load_form``  (item 1)
D. From cochains to plottable fields: densities and vector proxies
E. 1D plots  (item 2)
F. 2D plots  (item 3)
G. 3D plots  (item 4)
H. Animations  (item 5)
I. Mesh plots  (item 6)
J. Tests
K. Documentation
L. Order of work
M. Open questions for Chris
"""

# ruff: noqa

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

# =============================================================================
# A. Package layout and dependencies
# =============================================================================
#
# New subpackage ``python/declib/post/``, importable WITHOUT the compiled
# extension, MPI or PETSc, so that a laptop with only NumPy and h5py can read
# a file written on a cluster:
#
#   declib/post/__init__.py     re-exports the public functions below
#   declib/post/hdf5.py         FormData, MeshData, load_form, load_mesh,
#                               list_forms, open_series (h5py + NumPy only)
#   declib/post/cells.py        cell geometry of the structured complex:
#                               coordinates of primal/dual cells, measures,
#                               quadrature points, tangents and normals,
#                               boundary/interior classification
#   declib/post/orientation.py  sign rules, a NumPy port of
#                               include/declib/stag/orientation.hpp
#   declib/post/fields.py       densities and offline vector proxies
#                               (NumPy port of ProxyReconstruction)
#   declib/post/plot1d.py       matplotlib, 1D
#   declib/post/plot2d.py       matplotlib, 2D
#   declib/post/plot3d.py       pyvista, 3D
#   declib/post/animate.py      animations for 1D, 2D, 3D
#   declib/post/mesh.py         mesh plots, 1D/2D matplotlib, 3D pyvista
#
# ``declib/__init__.py`` imports ``_core`` eagerly, so ``import declib.post``
# would pull in PETSc. Fix: make ``declib/__init__.py`` import ``_core``
# lazily, or ship the post-processing code so that ``declib.post`` does not
# trigger the parent import (check which is less invasive; the first keeps
# one package name). Done when ``python -c "import declib.post"`` works in a
# venv that has numpy and h5py but no petsc4py.
#
# Dependencies, all optional and imported inside the functions that need
# them, with an ImportError that names the missing package:
#   - numpy, h5py: loading and analysis;
#   - matplotlib (>= 3.7): 1D/2D plots, 1D/2D mesh plots, 1D/2D animations;
#     ffmpeg on PATH for .mp4, pillow for .gif;
#   - pyvista (>= 0.43): 3D plots, 3D mesh plots, 3D animations (off-screen
#     rendering for files; imageio-ffmpeg for .mp4).
# Add them to docs/requirements.txt (for the docs figures) and to the CI
# Python environment, and to tools/cloud-setup.sh's venv.
#
# The same mesh/geometry code also works on a live ``DiscreteManifold``
# (``MeshData.from_manifold``), so the mesh plots in item 6 do not need a
# file. The hand-written diagrams in docs/user-guide/figures/make_figures.py
# stay as they are (they are stylised SVG); the new mesh plots can add real
# figures next to them.

# =============================================================================
# B. What the files contain (facts the loader relies on)
# =============================================================================
#
# From the CheckpointFile reference (include/declib/io/checkpoint.hpp),
# format version 1:
#   - root attributes ``declib_format_version`` and ``declib_version``;
#   - ``/meshes/<mesh>`` attributes: backend ("stag"), dim, cells, boundary
#     ("periodic" | "ghosted" | "none" per axis, comma separated),
#     dual_boundary, stencil_width, mapping ("straight_on_primal" |
#     "twisted_on_primal"), geometry ("uniform"), lengths, origin, ranks,
#     ownership_x/y/z;
#   - ``/forms/<form>`` attributes: mesh, degree, orientation, complex,
#     bundle_kind, bundle_rank, fiber_orientation, boundary_space,
#     time_dependent, natural_boundary_data; one dataset per stratum
#     (vertex, edge_x, edge_y, edge_z, face_xy, face_xz, face_yz, element)
#     named after the PRIMAL cells that store the values (a dual-hosted form
#     is stored on the primal cells its dual cells cross);
#   - datasets in natural order, shape (Nz, Ny, Nx[, r]) in C order (z
#     slowest), the trailing r only when the fiber rank r > 1; a time series
#     adds a leading step axis and a ``time`` dataset of shape (steps, 1);
#   - along every axis the stratum does not extend along the extent is N+1;
#     on a NON-periodic axis all N+1 planes are real cells; on a PERIODIC
#     axis plane N repeats plane 0 and must be dropped (item 1);
#   - boundary spaces: ``values`` (cells[, r]) and ``cells`` (columns:
#     stratum axis mask, i, j, k); natural boundary data of a dual-hosted
#     form likewise under ``natural_boundary_data`` /
#     ``natural_boundary_cells``.
#
# The TODO.md item also plans a format version 2 without the repeated plane.
# The loader reads the version attribute and trims only for version 1, so it
# keeps working when version 2 lands; it refuses versions it does not know.
#
# Only the extended dual boundary is assumed (``DualBoundary::Truncated`` is
# being removed); if a file says "truncated", the loader reads it the same
# way and the mesh plots draw no extended boundary dual cells.

# =============================================================================
# C. Loading: FormData and load_form  (item 1)
# =============================================================================


@dataclass(frozen=True)
class MeshData:
    """A structured mesh as saved in a file (or taken from a live manifold).

    All tuples are ordered by axis (x, y, z) and have ``dim`` entries.
    """

    name: str
    dim: int
    cells: tuple[int, ...]  # N per axis
    lengths: tuple[float, ...]
    origin: tuple[float, ...]
    periodic: tuple[bool, ...]
    mapping: Literal["straight_on_primal", "twisted_on_primal"]
    dual_boundary: Literal["extended", "truncated"]

    @property
    def spacing(self) -> tuple[float, ...]:
        """Cell size h = L / N per axis (uniform geometry)."""
        raise NotImplementedError

    def vertex_coordinates(self, axis: int) -> np.ndarray:
        """Primal vertex planes x_0..x_N along ``axis`` (N+1 values, also on periodic axes)."""
        raise NotImplementedError

    def center_coordinates(self, axis: int) -> np.ndarray:
        """Element centres x_{i+1/2} along ``axis`` (N values) = dual vertex planes."""
        raise NotImplementedError

    @classmethod
    def from_manifold(cls, M) -> MeshData:
        """Read a live ``declib.DiscreteManifold`` (needs the compiled extension)."""
        raise NotImplementedError


Stratum = Literal["vertex", "edge_x", "edge_y", "edge_z", "face_xy", "face_xz", "face_yz", "element"]


@dataclass
class FormData:
    """A form read from a file, as NumPy arrays per stratum.

    Arrays are indexed ``[step, i, j, k, c]``: the HDF5 (z, y, x) order is
    transposed to (x, y, z) so that ``values["edge_x"][s, i, j]`` is the edge
    starting at vertex (i, j), matching ``np.meshgrid(..., indexing="ij")``
    and the (i, j, k) element indices of the docs. The step axis is always
    present (length 1 for a form saved without a time) and the component
    axis always present (length r, 1 for a scalar fiber), so plotting code
    has one shape to handle; ``squeeze()`` drops both when they have length 1.

    After trimming, the extent along an axis is: N for strata that span the
    axis; N+1 for strata that do not span it on a non-periodic axis; N on a
    periodic axis.
    """

    name: str
    mesh: MeshData
    degree: int
    orientation: Literal["straight", "twisted"]
    complex: Literal["primal", "dual"]  # where the form is hosted
    bundle_rank: int
    values: dict[str, np.ndarray]  # stratum -> array [step, i, j, k, c]
    times: np.ndarray | None  # None for a form saved without a time
    steps: np.ndarray  # indices of the steps that were read
    boundary_values: dict[str, np.ndarray] | None = None
    """Natural boundary data (extended boundary dual cells), keyed like
    ``values`` by the storage stratum, as arrays with the extra -1 / N planes
    described in structured-grids.rst; None when the form has none."""

    def coordinates(self, stratum: str) -> tuple[np.ndarray, ...]:
        """Coordinates of the point that represents each stored cell.

        The point is the centre of the PRIMAL cell named by the stratum,
        which is also where the dual cell crosses it: for a primal-hosted
        form it is the cell centre, for a dual-hosted form the intersection
        point (dual vertex = element centre, dual edge crossing a face =
        face centre, and so on). Returned as ``meshgrid(indexing="ij")``
        arrays with the trimmed shape.
        """
        raise NotImplementedError

    def measures(self, stratum: str) -> np.ndarray:
        """Measure of each represented cell (primal or dual as hosted).

        Dual cells crossing primal cells in a boundary plane are half (or
        quarter, eighth) cells; this is where that shows up, so densities of
        dual forms come out right at a non-periodic boundary.
        """
        raise NotImplementedError

    def squeeze(self) -> FormData:
        """Drop the step axis when one step was read and the component axis when r = 1."""
        raise NotImplementedError


def list_forms(path: str) -> dict[str, dict]:
    """Names of the forms in ``path`` with their attributes (mesh, type, steps, times).

    The h5py-only counterpart of ``CheckpointFile.forms`` / ``form_type`` /
    ``times``; use it to find what to plot.
    """
    raise NotImplementedError


def load_mesh(path: str, name: str | None = None) -> MeshData:
    """Read the mesh ``name`` (the only mesh when None) from a checkpoint file."""
    raise NotImplementedError


def load_form(
    path: str,
    name: str,
    step: int | slice | Sequence[int] | None = None,
    *,
    time: float | None = None,
    trim_periodic: bool = True,
    boundary_data: bool = False,
) -> FormData:
    """Load the form ``name`` of a checkpoint file into NumPy arrays (item 1).

    Reads with h5py only; no MPI, PETSc or compiled extension is needed.

    Parameters
    ----------
    path : str
        HDF5 file written by ``CheckpointFile``.
    name : str
        Form name.
    step : int, slice, sequence of int or None
        Steps of a time series to read: an int (negative counts from the
        end), a slice or a list; None reads ALL steps (``FormData.values``
        then has one entry per step). Must be None for a form saved without
        a time. Only the requested steps are read from disk (h5py hyperslab).
    time : float, optional
        Read the step saved at this time instead (relative tolerance 1e-8,
        as ``CheckpointFile.load_at_time``).
    trim_periodic : bool, default True
        For format version 1, drop the last plane along every periodic axis
        the stratum does not span (it repeats plane 0). Check while trimming
        that it does equal plane 0 and warn if not (it always should). False
        returns the raw datasets, useful for closed periodic plots (the
        plotting functions re-append plane 0 themselves where a plot needs
        it, e.g. pcolormesh on a periodic axis).
    boundary_data : bool, default False
        Also read the natural boundary data into ``FormData.boundary_values``.

    Returns
    -------
    FormData

    Raises
    ------
    KeyError
        If the file has no form ``name``.
    ValueError
        For a boundary-space form (use ``load_boundary_form``), an unknown
        ``declib_format_version``, or a step/time that does not exist.
    """
    raise NotImplementedError


def load_boundary_form(path: str, name: str, step=None):
    """Load a form saved from a ``BoundaryFormSpace``.

    Returns the ``cells`` table (axis mask, i, j, k), the values
    [step, cell, c] and, for plotting, the coordinates of each boundary cell
    (cell centre in the boundary face). Plotting boundary forms is not part
    of the request; 2D/3D scatter plots on the boundary are a natural
    follow-up and are listed in section M.
    """
    raise NotImplementedError


def open_series(path: str, name: str, **load_kwargs):
    """Lazy view of a time series: ``len()``, ``times``, and ``[s] -> FormData``.

    Keeps the h5py file open and reads one step per access, so animations of
    long 3D series do not load everything into memory. Context manager.
    """
    raise NotImplementedError


# =============================================================================
# D. From cochains to plottable fields
# =============================================================================
#
# A file holds cochains: integrals over cells. Plots need point values.
#
# Densities. A k-form value divided by the measure of its cell, the default
# for 1-forms in 1D, 2-forms in 2D and 3-forms in 3D (``density=True``
# everywhere; False plots raw cochain values). Dual cells use dual measures,
# with the half cells at a non-periodic boundary (``FormData.measures``).
#
# Vector proxies. For 1-forms and (n-1)-forms in 2D and 3D the plots need a
# vector per point. Two sources, in this order:
#   (a) a saved proxy: a 0-form with a trivial bundle of rank n written from
#       ``ProxyReconstruction`` (``examples/checkpoint.py`` saves one); the
#       plot functions take such a FormData directly;
#   (b) an offline reconstruction ``proxy(data, kind, location)`` that is a
#       NumPy port of ``ProxyReconstruction``: cubical Whitney form evaluated
#       at element centres (default) or vertices, averaging the two
#       neighbouring values along each axis, same FieldKind meaning
#       (ONE_FORM: vector u of u^flat; N_MINUS_ONE_FORM: flux vector F of
#       i_F vol; COMPONENTS: coefficients in dx^I). Signs and the
#       straight/twisted and primal/dual-hosted readings come from
#       ``declib/post/orientation.py``, which ports orientation.hpp
#       (``complement_sign``, inner/outer orientation of a cell spanning the
#       sorted axes) and is tested against the C++ operator (section J), so
#       there is still one source of truth for signs.
# In 2D, degree 1 is both a 1-form and an (n-1)-form, so 2D vector plots of
# a degree-1 form need ``kind`` (no default, like ``FieldKind`` in C++); in
# 3D the degree decides (1 -> ONE_FORM, 2 -> N_MINUS_ONE_FORM) and ``kind``
# is optional.
#
# Analysis helpers that fall out of the above and are cheap to add:
#   - ``norms(data)``: discrete L2 (with the diagonal Hodge star weights,
#     i.e. measures), max and integral (sum of an n-form) per step, for
#     conservation and convergence checks from files;
#   - ``difference(a, b)``: compare two FormData on the same mesh (or a
#     coarse and a fine mesh by restriction of the fine cochain, which is
#     exact for cochains: sum the fine cells inside each coarse cell), for
#     convergence studies like interior-study/rates-*.txt;
#   - ``time_series(data, reducer)``: a reducer per step (norm, integral,
#     value at a point) as an array, and ``plot_time_series`` for it.


def density(data: FormData) -> FormData:
    """Divide each cochain value by the measure of its (primal or dual) cell."""
    raise NotImplementedError


def proxy(
    data: FormData,
    kind: Literal["one_form", "n_minus_one_form", "components"] | None = None,
    location: Literal["cells", "vertices"] = "cells",
) -> FormData:
    """Vector proxy of a cochain at element centres or vertices (NumPy ``ProxyReconstruction``).

    Returns a 0-form-like FormData whose component axis holds the n vector
    components (times the fiber rank). Exact for constant fields, second
    order on uniform grids, first order next to a non-periodic boundary,
    as the C++ operator.
    """
    raise NotImplementedError


def norms(data: FormData, kind: Literal["l2", "max", "integral"] = "l2") -> np.ndarray:
    """One value per step (and component)."""
    raise NotImplementedError


# =============================================================================
# E. 1D plots  (item 2)
# =============================================================================
#
# Placement on the line:
#   primal 0-form    vertices x_i                -> line + markers
#   dual 0-form      element centres x_{i+1/2}   -> line + markers
#   primal 1-form    edges [x_i, x_{i+1}]        -> piecewise constant
#                    (``ax.stairs``) of the density
#   dual 1-form      dual edges [x_{i-1/2}, x_{i+1/2}], half cells at the
#                    ends of a bounded axis       -> piecewise constant
# ``style="points"`` plots every value at its representative point instead.
# On a periodic axis the line is closed (plane 0 repeated at x_N) so the plot
# shows the wrap. Natural boundary data, when loaded, is drawn as separate
# markers at the ends. Fiber rank > 1: one line per component (labelled
# ``name_c``), or ``component=c`` for one.


def plot_1d(
    data: FormData,
    step: int = -1,
    *,
    ax=None,
    density: bool = True,
    style: Literal["auto", "line", "stairs", "points"] = "auto",
    component: int | None = None,
    show_boundary_data: bool = True,
    **line_kwargs,
):
    """Plot a 1D 0-form or 1-form with matplotlib. Returns the Axes (and artists for animations)."""
    raise NotImplementedError


# =============================================================================
# F. 2D plots  (item 3)
# =============================================================================
#
# Scalars:
#   primal 0-form  on vertices      -> pcolormesh(shading="gouraud") on the
#                                      vertex grid, or contourf
#   dual 0-form    on element centres -> pcolormesh(shading="flat") over the
#                                      primal elements (each value fills the
#                                      primal element its dual vertex is in)
#   primal 2-form  on elements      -> pcolormesh flat over elements, density
#   dual 2-form    on vertices      -> pcolormesh flat over the DUAL cells
#                                      (edges at x_{i+1/2}, clipped to the
#                                      domain: half/quarter cells at a
#                                      bounded edge), density with dual areas
# ``style`` picks "pcolormesh" (default, shows the cell structure) or
# "contourf" (smooth, at the representative points). Periodic axes: append
# plane 0 so the field covers the whole domain. Colour limits ``vmin/vmax``,
# colormap, colourbar on by default; ``ax.set_aspect("equal")``.
#
# Vectors (1-forms and (n-1)-forms, or saved proxies):
#   ``plot_vector_2d(..., style="quiver")``: arrows of ``proxy(...)`` at the
#       element centres (or vertices), subsampled by ``stride`` (default
#       chosen to give about 32 arrows per axis), scale shared across
#       animation frames;
#   ``plot_vector_2d(..., style="magnitude")``: |v| as a pcolormesh, with
#       an optional quiver overlay of unit (or scaled) arrows
#       (``arrows=True``).
# Fiber rank > 1: ``component`` selects the fiber component.


def plot_scalar_2d(
    data: FormData,
    step: int = -1,
    *,
    ax=None,
    density: bool = True,
    style: Literal["pcolormesh", "contourf"] = "pcolormesh",
    component: int | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "viridis",
    colorbar: bool = True,
    **kwargs,
):
    """Plot a 2D 0-form or 2-form with matplotlib."""
    raise NotImplementedError


def plot_vector_2d(
    data: FormData,
    step: int = -1,
    *,
    kind: Literal["one_form", "n_minus_one_form"] | None = None,
    style: Literal["quiver", "magnitude"] = "quiver",
    location: Literal["cells", "vertices"] = "cells",
    ax=None,
    stride: int | None = None,
    arrows: bool = False,
    scale: float | None = None,
    component: int | None = None,
    cmap: str = "viridis",
    colorbar: bool = True,
    **kwargs,
):
    """Plot a 2D 1-form or (n-1)-form (or a saved vector proxy) as a quiver or magnitude plot.

    ``kind`` is required for a degree-1 cochain (both readings exist in 2D)
    and ignored for a saved proxy.
    """
    raise NotImplementedError


# =============================================================================
# G. 3D plots  (item 4)
# =============================================================================
#
# Grid: ``pyvista.ImageData`` with dimensions N+1 per axis, spacing h and
# origin from the mesh (uniform geometry), built once per mesh and cached.
# Values on vertices become point_data, values on elements cell_data:
#   primal 0-form -> point data;   dual 0-form -> cell data;
#   primal 3-form -> cell data (density);
#   dual 3-form   -> point data, or cell data of a second ImageData shifted by
#                    h/2 for the dual cells (``dual_cells=True``), clipped at
#                    a bounded face.
# Periodic axes: append plane 0 for point data.
#
# Scalar styles: "slices" (three orthogonal slices, positions settable,
# default through the centre), "volume" (``add_volume``), "isosurface"
# (``contour`` with given levels), "clip" (``clip_box`` cut-away).
# Vector styles: "glyphs" (``glyph(orient=..., scale=...)`` of the proxy at
# element centres, subsampled by ``stride``, coloured by magnitude) and
# "magnitude" (|v| with the scalar styles above), optional streamlines as a
# later extra. All functions take an optional ``plotter`` to draw into
# (so panels and animations reuse it), return the Plotter, and support
# ``off_screen=True`` + ``screenshot=path``.


def plot_scalar_3d(
    data: FormData,
    step: int = -1,
    *,
    plotter=None,
    density: bool = True,
    style: Literal["slices", "volume", "isosurface", "clip"] = "slices",
    slices: Sequence[float] | None = None,
    levels: Sequence[float] | int | None = None,
    component: int | None = None,
    clim: tuple[float, float] | None = None,
    cmap: str = "viridis",
    show_mesh: bool = False,
    off_screen: bool = False,
    screenshot: str | None = None,
    **kwargs,
):
    """Plot a 3D 0-form or 3-form with pyvista."""
    raise NotImplementedError


def plot_vector_3d(
    data: FormData,
    step: int = -1,
    *,
    kind: Literal["one_form", "n_minus_one_form"] | None = None,
    style: Literal["glyphs", "magnitude"] = "glyphs",
    location: Literal["cells", "vertices"] = "cells",
    plotter=None,
    stride: int | None = None,
    scale: float | None = None,
    magnitude_style: Literal["slices", "volume", "isosurface", "clip"] = "slices",
    component: int | None = None,
    clim: tuple[float, float] | None = None,
    cmap: str = "viridis",
    off_screen: bool = False,
    screenshot: str | None = None,
    **kwargs,
):
    """Plot a 3D 1-form or 2-form (or a saved vector proxy) as glyphs or a magnitude plot."""
    raise NotImplementedError


# =============================================================================
# H. Animations  (item 5)
# =============================================================================
#
# One entry point that dispatches on dimension and form type to the plot
# functions above, so every plot in E-G animates the same way:
#   - 1D/2D: matplotlib ``FuncAnimation``; the first frame is drawn by the
#     plot function, later frames update the artists in place
#     (``Line2D.set_ydata``, ``QuadMesh.set_array``, ``Quiver.set_UVC``)
#     rather than redrawing, so long series stay fast. Saved with
#     ``FFMpegWriter`` (.mp4) or ``PillowWriter`` (.gif) by extension;
#     returned unsaved for notebooks (``to_jshtml``).
#   - 3D: pyvista off-screen Plotter, ``open_movie`` / ``open_gif``, update
#     the mesh arrays in place and ``write_frame`` per step; camera fixed
#     from the first frame.
# Colour limits fixed across frames: ``clim="global"`` (default; min/max
# over all steps, computed in one pass over the lazy series),
# ``"per_frame"``, or explicit values. Title shows ``t = ...`` from the file.
# Frames are read lazily through ``open_series``.


def animate(
    path: str,
    name: str,
    output: str | None = None,
    *,
    steps: slice | Sequence[int] | None = None,
    plot: Callable | None = None,
    fps: int = 10,
    clim: Literal["global", "per_frame"] | tuple[float, float] = "global",
    title: str | Callable[[float], str] = "t = {t:.3g}",
    dpi: int = 150,
    **plot_kwargs,
):
    """Animate a saved time series; ``plot`` defaults to the plot function for its dimension and type.

    ``plot_kwargs`` go to the plot function (``style``, ``kind``,
    ``component``...). Writes ``output`` (.mp4, .gif) when given; otherwise
    returns the matplotlib Animation (1D/2D) or raises for 3D, which needs a
    file.
    """
    raise NotImplementedError


# =============================================================================
# I. Mesh plots  (item 6)
# =============================================================================
#
# Cells come from ``declib/post/cells.py``, computed from MeshData only, so
# the same plots work from a file (``load_mesh``), from a FormData
# (``data.mesh``) or from a live manifold (``MeshData.from_manifold``).
#
# What is drawn:
#   primal  vertices (points), edges (segments); in 3D also faces (light
#           translucent quads, off by default).
#   dual    dual vertices at element centres (uniform geometry: circumcentre
#           = barycentre), dual edges joining neighbouring centres and, on a
#           bounded axis, the half edges from the last centre to the
#           boundary; with the extended dual boundary also the boundary dual
#           cells lying in the boundary (boundary dual vertices at the
#           centres of boundary edges/faces, boundary dual edges inside the
#           boundary faces), exactly the cells of the dual-boundary figure in
#           boundary-conditions.rst.
#   periodic axes: dual edges crossing the periodic seam are drawn as two
#           halves (one at each side of the domain), clipped to the domain.
# ``which="primal" | "dual" | "both"``; in "both" the dual is dashed
# (matplotlib ``linestyle="--"``; pyvista: dashed lines are not supported by
# VTK rendering, so the dual is drawn as tubes/lines in a second colour and
# split into short segments to give a dashed look; check whether
# ``render_lines_as_tubes`` + segmenting looks right).
# Colours follow the docs figures: primal blue #1d4ed8, dual orange #c2410c.
#
# Interior and boundary pieces, ``part="all" | "interior" | "boundary"``,
# applied to each complex (also in the overlay):
#   primal boundary   cells lying in a boundary plane of a non-periodic axis;
#   primal interior   the rest;
#   dual boundary     the extended boundary dual cells (in the boundary) and,
#                     optionally (``include_half_cells=True``), the half
#                     dual cells crossing boundary primal cells;
#   dual interior     dual cells inside the domain (half cells included
#                     unless counted as boundary above).
# A periodic mesh has no boundary: "boundary" draws nothing and warns.
# Boundary pieces can be drawn with a heavier line (``boundary_style``).
#
# Quadrature points (``quadrature=order`` or False), per entity family
# selected by ``quadrature_on=("edges", "faces", ...)`` and complex: the
# tensor Gauss-Legendre rule the de Rham map uses
# (src/stag/uniform_geometry.cpp: npts = max(1, (order + 2) // 2) points per
# spanned axis, nodes on [0, 1] mapped to each cell), on primal and dual
# cells, half dual cells and boundary dual cells included. Vertices have one
# "point" (themselves).
#
# Tangents and normals at the quadrature points (``tangents=True``,
# ``normals=True``), drawn with quiver (matplotlib ``quiver``, pyvista
# ``arrows``/glyphs), length a fraction of h:
#   - edge tangents along the edge's INNER orientation (primal: +x_a for an
#     edge along a; dual: from the outer orientation of the primal cell it
#     crosses, via orientation.py);
#   - (n-1)-cell normals along the OUTER orientation: edge normals in 2D,
#     face normals in 3D, matching the FieldKind.N_MINUS_ONE_FORM reading
#     ("the unit normal nu of an (n-1)-cell along its outer orientation").
# These use the same sign rules as the operators, so the plot doubles as a
# visual check of the conventions in structured-grids.rst.
#
# Index labels (``labels=None | "ijk" | "natural" | "stratum"``), per entity
# family selected by ``labels_on``: "ijk" prints the element index (i, j, k)
# of the storage slot (the index FormView and the docs use; dual cells show
# the primal cell they cross, boundary dual cells their -1 / N slot);
# "natural" the flat index into the trimmed FormData array of that stratum;
# "stratum" adds the DMStag slot name (LEFT, DOWN, ELEMENT, ...). Labels are
# off by default and warn above ~2000 labels. In 3D: pyvista
# ``add_point_labels``.


def plot_mesh(
    mesh: MeshData | FormData | str,
    *,
    which: Literal["primal", "dual", "both"] = "both",
    part: Literal["all", "interior", "boundary"] = "all",
    include_half_cells: bool = False,
    entities: Sequence[Literal["vertices", "edges", "faces"]] = ("vertices", "edges"),
    quadrature: int | Literal[False] = False,
    quadrature_on: Sequence[str] = ("edges",),
    tangents: bool = False,
    normals: bool = False,
    labels: Literal["ijk", "natural", "stratum"] | None = None,
    labels_on: Sequence[str] = ("vertices",),
    ax=None,
    plotter=None,
    primal_style: dict | None = None,
    dual_style: dict | None = None,
    boundary_style: dict | None = None,
    off_screen: bool = False,
    screenshot: str | None = None,
):
    """Plot the primal and/or dual mesh: matplotlib in 1D/2D, pyvista in 3D.

    ``mesh`` may be a MeshData, a FormData (its mesh) or a file path (its only
    mesh). Returns the Axes (1D/2D) or Plotter (3D).
    """
    raise NotImplementedError


def mesh_entities(mesh: MeshData, complex: Literal["primal", "dual"], k: int,
                  part: Literal["all", "interior", "boundary"] = "all") -> dict:
    """The geometry behind ``plot_mesh``, as arrays, for users who plot themselves.

    Returns vertices of each k-cell (shape [cells, 2**k, dim]), centres,
    measures, storage (stratum, i, j, k) indices, boundary flags, quadrature
    points/weights, and unit tangents or normals with their signs.
    """
    raise NotImplementedError


# =============================================================================
# J. Tests  (python/tests/test_post.py, described in docs/developer/testing.rst)
# =============================================================================
#
# Loader (needs the compiled extension only to WRITE the files):
#   - round trip over dimensions 1-3, both mappings, both orientations, all
#     degrees, periodic and bounded and mixed axes, scalar and rank-2 fibers:
#     save a form whose cochain values encode their own (stratum, i, j, k)
#     (from_function of a known polynomial, or values set through FormView
#     indices), load with ``load_form``, and check every entry, the trimmed
#     shapes, and that ``trim_periodic=False`` keeps plane N == plane 0;
#   - time series: all steps, a slice, negative steps, ``time=``; lazy
#     ``open_series`` reads the same values;
#   - natural boundary data and boundary-space forms;
#   - a file written on 4 ranks equals the one written on 1 (CTest runs it
#     under mpiexec), and ``import declib.post`` works with h5py and numpy only
#     (subprocess with the extension hidden).
# Fields:
#   - ``proxy`` equals the C++ ``ProxyReconstruction`` (saved in the same
#     file) to round-off, for every FieldKind, location, orientation,
#     mapping, dimension and boundary type: this pins the ported sign rules;
#   - ``density`` of from_function(constant) is that constant, also on the
#     half dual cells; ``norms("integral")`` equals the sum of an n-form;
#   - Stokes from the file: sum of the density of d u over a cell equals the
#     boundary sum, as a check on ``measures``.
# Plots (matplotlib Agg, pyvista off-screen; pyvista tests run where pyvista
# is installed, which CI guarantees):
#   - each plot function runs on every form type it accepts and refuses the
#     others with a TypeError naming the right function;
#   - the plotted arrays are right: QuadMesh array equals the density,
#     Quiver U/V equal the proxy, pyvista point/cell data equal the values
#     (inspect artists, not pixels);
#   - mesh plots: number of segments/points per (which, part) equals the
#     counted cells (e.g. 2D bounded N x M primal edges N(M+1)+M(N+1)),
#     dashed linestyle on the dual in the overlay, quadrature point count
#     cells * npts**k, tangent/normal vectors equal those from orientation.py,
#     label texts equal the expected indices;
#   - animations: a 3-step series writes a .gif with 3 frames (pillow) and a
#     3D .gif off-screen; .mp4 when ffmpeg is present.

# =============================================================================
# K. Documentation
# =============================================================================
#
# - New user-guide page ``docs/user-guide/post-processing.rst`` ("Post-
#   processing and plotting"), added to the docs/index.rst toctree after
#   checkpointing (no existing page fits: checkpointing.rst covers writing
#   files and ParaView). It covers: loading and the array layout (axis
#   order, trimming, step/component axes), densities and proxies (with the
#   FieldKind readings and the boundary accuracy), each plot family with a
#   short example and a rendered figure, animations, and mesh plots with
#   figures of the primal/dual overlay, boundary pieces, quadrature points
#   with tangents/normals, and labels.
# - Figures for that page are generated by the new functions from
#   ``examples/checkpoint.py`` and a small advection run, by a script in
#   docs/user-guide/figures (committed as SVG/PNG, as make_figures.py does).
# - Python API: autosummary entries for ``declib.post`` in docs/api/python.rst;
#   NumPy docstrings everywhere, cross-referencing ``:cpp:class:`` entities
#   (ProxyReconstruction, CheckpointFile, FormView).
# - checkpointing.rst: replace "post-processing tools ... are not
#   implemented yet" with a link to the new page.
# - New example ``examples/plot_checkpoint.py`` (reads heat.h5 from
#   examples/checkpoint.py, plots, writes a gif), run as a test.
# - README status list, TODO.md (remove the post-processing half of the
#   item), architecture.rst (``declib.post`` depends on h5py only), testing.rst.

# =============================================================================
# L. Order of work (each a separate pull request on its own branch)
# =============================================================================
#
# 1. Loader, MeshData, cells.py geometry, orientation.py, density/proxy and
#    their tests; the lazy ``_core`` import. (Items 1 and D.)
# 2. Mesh plots in 1D/2D/3D. (Item 6; reuses cells.py and orientation.py,
#    and gives a visual check of the geometry before the field plots.)
# 3. 1D and 2D field plots. (Items 2, 3.)
# 4. 3D field plots. (Item 4.)
# 5. Animations, the example and the user-guide page. (Item 5, K.)
# Format version 2 (no repeated plane, written via HDF5 hyperslabs) is the
# other half of the TODO.md item; it is independent and can come before or
# after; the loader handles both.

# =============================================================================
# M. Open questions for Chris
# =============================================================================
#
# Defaults chosen above; say if any should change:
#   1. Axis order of the returned arrays: (x, y, z) ("ij", transposed from
#      the file's (z, y, x)). Alternative: keep the file order.
#   2. ``load_form(step=None)`` reads all steps. Alternative: last step,
#      like ``CheckpointFile.load``.
#   3. Densities (value / cell measure) by default for k-forms in plots,
#      raw cochain values with ``density=False``.
#   4. Package name ``declib.post`` (from TODO.md) importable without PETSc.
#   5. Dual mesh in 3D overlays: VTK has no dashed lines; segmented lines in
#      a second colour as the stand-in. Acceptable?
#   6. Half dual cells at a boundary count as interior (dual cells crossing
#      the domain) unless ``include_half_cells=True``; the extended dual
#      cells are the dual boundary.
# Possible extras, not planned unless asked: plots of boundary-space forms
# on the boundary; streamlines in 2D/3D; line-outs (values along a line) and
# 2D slices of 3D data with matplotlib; convergence-rate tables from a set of
# files of the same run at several resolutions.
