"""Reading checkpoint files with h5py: meshes, forms and time series."""

from __future__ import annotations

import os
import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from declib.post import cells as _cells

#: Versions of the checkpoint layout this module reads.
SUPPORTED_FORMAT_VERSIONS = (1, 2)


def _h5py():
    try:
        import h5py
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ImportError("declib.post needs h5py to read checkpoint files (pip install h5py)") from err
    return h5py


def _str(v) -> str:
    return v.decode() if isinstance(v, bytes | np.bytes_) else str(v)


@dataclass(frozen=True)
class MeshData:
    """A structured mesh with a rectilinear geometry, as saved in a checkpoint file.

    All tuples are ordered by axis (x, y, z) and have :attr:`dim` entries.
    Build one with :func:`load_mesh`, take it from a :class:`FormData`
    (``data.mesh``), or read a live mesh with :meth:`from_manifold`.
    """

    name: str
    """Name of the mesh in its file (empty for a live mesh)."""
    dim: int
    """Dimension :math:`n`."""
    cells: tuple[int, ...]
    """Elements :math:`N` per axis."""
    lengths: tuple[float, ...]
    """Domain extent :math:`L` per axis."""
    origin: tuple[float, ...]
    """Low corner of the domain."""
    periodic: tuple[bool, ...]
    """Whether each axis is periodic."""
    mapping: str = "straight_on_primal"
    """``"straight_on_primal"`` or ``"twisted_on_primal"``."""
    uniform: tuple[str, ...] | None = None
    """The complex with uniform cells per axis, ``"primal"`` or ``"dual"``
    (``None``: ``"primal"`` on every axis, as in files of format version 1).
    ``"dual"`` only matters on a non-periodic axis."""

    def __post_init__(self):
        if self.uniform is not None:
            if len(self.uniform) != self.dim or any(u not in ("primal", "dual") for u in self.uniform):
                raise ValueError(f"uniform must hold 'primal' or 'dual' per axis, got {self.uniform!r}")

    def dual_uniform(self, axis: int) -> bool:
        """Whether ``axis`` is non-periodic with uniform dual cells (irregular primal cells at the walls)."""
        return self.uniform is not None and self.uniform[axis] == "dual" and not self.periodic[axis]

    @property
    def spacing(self) -> tuple[float, ...]:
        """Uniform cell size :math:`h` per axis, :math:`L / N` (or :math:`L / (N + 1)` with uniform dual cells)."""
        return tuple(L / (N + 1 if self.dual_uniform(a) else N)
                     for a, (L, N) in enumerate(zip(self.lengths, self.cells)))

    def vertex(self, axis: int, i) -> np.ndarray:
        """Primal vertex plane :math:`x_i` along ``axis`` for (an array of) indices ``i``, ghost indices included."""
        i = np.asarray(i, dtype=float)
        o, h, N = self.origin[axis], self.spacing[axis], self.cells[axis]
        if not self.dual_uniform(axis):
            return o + h * i
        x = o + h * (i + 0.5)
        x = np.where(i < 0, o + h * (i - 0.5), x)
        x = np.where(i > N, o + h * (i + 1.5), x)
        x = np.where(i == 0, o, x)
        return np.where(i == N, o + self.lengths[axis], x)

    def centre(self, axis: int, i) -> np.ndarray:
        """Dual vertex plane :math:`c_i` along ``axis`` (inside element ``i``), ghost indices included.

        With uniform primal cells it is the element midpoint; with uniform
        dual cells it is :math:`o + (i + 1) h`, a distance :math:`h` from the
        wall for the boundary elements.
        """
        i = np.asarray(i, dtype=float)
        o, h, N = self.origin[axis], self.spacing[axis], self.cells[axis]
        if not self.dual_uniform(axis):
            return o + h * (i + 0.5)
        c = o + h * (i + 1)
        c = np.where(i < 0, o + h * i, c)
        return np.where(i >= N, o + h * (i + 2), c)

    def vertex_coordinates(self, axis: int) -> np.ndarray:
        """The :math:`N+1` vertex planes :math:`x_0, \\dots, x_N` along ``axis`` (also on a periodic axis)."""
        return self.vertex(axis, np.arange(self.cells[axis] + 1))

    def center_coordinates(self, axis: int) -> np.ndarray:
        """The :math:`N` dual vertex planes :math:`c_i` along ``axis``, one inside each element."""
        return self.centre(axis, np.arange(self.cells[axis]))

    def host(self, orientation: str) -> str:
        """Complex (``"primal"`` or ``"dual"``) hosting forms of ``orientation`` (``"straight"`` or ``"twisted"``)."""
        on_primal = (orientation == "straight") == (self.mapping == "straight_on_primal")
        return "primal" if on_primal else "dual"

    @classmethod
    def from_manifold(cls, manifold) -> MeshData:
        """Describe a live :class:`declib.manifold.DiscreteManifold` (needs the compiled extension).

        Only structured topologies with a rectilinear geometry are described.

        Raises
        ------
        ValueError
            For a curvilinear (:class:`declib.geometry.AnalyticGeometry`) mesh, not supported yet.
        """
        from declib.geometry import RectilinearGeometry
        from declib.mapping import GridMapping

        topo, geom = manifold.topology, manifold.geometry
        if not isinstance(geom, RectilinearGeometry):
            raise ValueError("declib.post describes rectilinear meshes only; curvilinear meshes are not supported yet")
        mapping = "straight_on_primal" if manifold.mapping == GridMapping.straight_on_primal() else "twisted_on_primal"
        return cls(name="", dim=manifold.dimension, cells=topo.cells, lengths=geom.lengths,
                   origin=geom.origin, periodic=topo.periodic, mapping=mapping, uniform=geom.uniform)


@dataclass
class BoundaryData:
    """Values on primal boundary cells: a boundary-space form, or the natural boundary data of a form.

    Rows follow the file: ``cells[m] = (mask, i, j, k)`` is the primal
    boundary cell spanning the axes ``mask`` at element index (i, j, k), and
    ``values[s, m, c]`` is component ``c`` at step ``s``. For a form hosted on
    the dual complex the value belongs to the extended boundary dual cell
    paired with that primal cell, which lies in the boundary.
    """

    mesh: MeshData
    cells: np.ndarray
    values: np.ndarray

    def coordinates(self) -> np.ndarray:
        """Point representing each primal boundary cell (its dual vertex plane along the spanned axes), shape (cells, dim)."""
        n = self.mesh.dim
        idx = self.cells[:, 1:1 + n]
        spans = (self.cells[:, :1] >> np.arange(n)) & 1
        cols = [np.where(spans[:, a] == 1, self.mesh.centre(a, idx[:, a]), self.mesh.vertex(a, idx[:, a]))
                for a in range(n)]
        return np.stack(cols, axis=1) if n else np.zeros((len(idx), 0))


@dataclass
class FormData:
    """A form read from a checkpoint file, as NumPy arrays per stratum.

    ``values[stratum]`` has shape ``(steps, n_x[, n_y[, n_z]], components)``:
    the file's (z, y, x) order is turned around to (x, y, z), so that
    ``values["edge_x"][s, i, j, 0]`` is the edge starting at vertex (i, j),
    matching ``np.meshgrid(..., indexing="ij")`` and the element indices of
    the user guide. The step axis is always there (length 1 for a form saved
    without a time) and so is the component axis (the fiber rank, 1 for a
    scalar form). Strata are named after the primal cells that store the
    values, as in the file: a form hosted on the dual complex is stored on the
    primal cells its dual cells cross.

    After trimming (the default of :func:`load_form`), a stratum has
    :math:`N` entries along an axis it spans and along a periodic axis, and
    :math:`N+1` along a non-periodic axis it does not span.
    """

    name: str
    """Name of the form in its file."""
    mesh: MeshData
    """Mesh of the form."""
    degree: int
    """Form degree :math:`k`."""
    orientation: str
    """``"straight"`` or ``"twisted"``."""
    complex: str
    """Complex hosting the form, ``"primal"`` or ``"dual"``."""
    bundle_rank: int
    """Fiber rank :math:`r` (number of components)."""
    values: dict[str, np.ndarray]
    """Stratum name to array of shape ``(steps, *extent, components)``."""
    times: np.ndarray | None = None
    """Time of each step read, or None for a form saved without a time."""
    steps: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=int))
    """Indices in the file of the steps read."""
    boundary: BoundaryData | None = None
    """Natural boundary data, when requested and saved."""
    trimmed: bool = True
    """Whether the repeated plane along periodic axes was dropped."""
    bundle_kind: str = "scalar"
    """Bundle kind as saved (``"scalar"``, ``"trivial"``, ``"tangent"``, ``"cotangent"``)."""

    @property
    def dim(self) -> int:
        """Mesh dimension."""
        return self.mesh.dim

    @property
    def num_steps(self) -> int:
        """Number of steps held."""
        return len(self.steps)

    @property
    def time_dependent(self) -> bool:
        """Whether the form was saved as a time series."""
        return self.times is not None

    def __getitem__(self, stratum: str) -> np.ndarray:
        return self.values[stratum]

    def stratum_mask(self, stratum: str) -> int:
        """Axis bit mask of ``stratum``."""
        return _cells.stratum_mask(stratum, self.dim)

    def coordinates(self, stratum: str) -> tuple[np.ndarray, ...]:
        """Points that represent the cells of ``stratum``, as ``meshgrid(indexing="ij")`` arrays.

        Each point is the centre of the primal cell named by the stratum,
        which is where the dual cell stored there crosses it: the cell centre
        for a primal-hosted form, the intersection point for a dual-hosted one
        (a dual vertex at an element centre, a dual edge through a face
        centre, and so on). Untrimmed data adds the repeated plane.
        """
        out = _cells.coordinates(self.mesh, self.stratum_mask(stratum))
        if self.trimmed:
            return out
        return tuple(_untrim(c, self.mesh, self.stratum_mask(stratum), self.mesh.lengths, axis_values=a)
                     for a, c in enumerate(out))

    def measures(self, stratum: str) -> np.ndarray:
        """Measure of the cell (primal, or the dual cell) behind each value of ``stratum``.

        Dual cells crossing primal cells in a boundary plane are half (or
        quarter, eighth) cells.
        """
        m = _cells.measures(self.mesh, self.stratum_mask(stratum), self.complex)
        return m if self.trimmed else _untrim(m, self.mesh, self.stratum_mask(stratum))

    def array(self, stratum: str | None = None, step: int | None = None, component: int | None = None) -> np.ndarray:
        """Values of one stratum without the axes of length 1.

        Parameters
        ----------
        stratum : str, optional
            Stratum name; may be left out when the form has one stratum.
        step : int, optional
            Position among the steps held (negative counts from the end);
            None keeps the step axis unless it has length 1.
        component : int, optional
            Fiber component; None keeps the component axis unless it has
            length 1.
        """
        if stratum is None:
            if len(self.values) != 1:
                raise ValueError(f"{self.name!r} has several strata {sorted(self.values)}; name one")
            stratum = next(iter(self.values))
        a = self.values[stratum]
        a = a[step] if step is not None else (a[0] if a.shape[0] == 1 else a)
        if component is not None:
            a = a[..., component]
        elif a.shape[-1] == 1:
            a = a[..., 0]
        return a

    def select(self, steps: int | slice | Sequence[int]) -> FormData:
        """The same form with only some of the steps held (positions, not file indices)."""
        idx = _positions(steps, self.num_steps)
        bnd = None
        if self.boundary is not None:
            bnd = replace(self.boundary, values=self.boundary.values[idx])
        return replace(self, values={k: v[idx] for k, v in self.values.items()},
                       times=None if self.times is None else self.times[idx], steps=self.steps[idx], boundary=bnd)

    def with_values(self, values: dict[str, np.ndarray], **changes) -> FormData:
        """A copy with other values (and optionally other attributes), for derived fields."""
        return replace(self, values=values, **changes)


def _untrim(a: np.ndarray, mesh: MeshData, mask: int, lengths=None, axis_values=None) -> np.ndarray:
    """Append plane 0 along every periodic axis ``mask`` does not span (coordinates get +L)."""
    for ax in range(mesh.dim):
        if mesh.periodic[ax] and not (mask >> ax & 1):
            first = np.take(a, [0], axis=ax)
            if axis_values is not None and ax == axis_values:
                first = first + lengths[ax]
            a = np.concatenate([a, first], axis=ax)
    return a


def _positions(steps, n: int) -> np.ndarray:
    if steps is None:
        return np.arange(n)
    if isinstance(steps, slice):
        return np.arange(n)[steps]
    if np.ndim(steps) == 0:
        s = int(steps)
        if not -n <= s < n:
            raise ValueError(f"step {s} out of range for {n} steps")
        return np.array([s % n])
    out = np.asarray(steps, dtype=int)
    if out.size and (out.min() < -n or out.max() >= n):
        raise ValueError(f"steps {list(out)} out of range for {n} steps")
    return out % n


def _mesh_from_group(name: str, g) -> MeshData:
    if _str(g.attrs.get("backend", "stag")) != "stag":
        raise ValueError(f"mesh {name!r}: only structured (stag) meshes are supported")
    geometry = _str(g.attrs.get("geometry", "uniform"))
    if geometry == "analytic":
        raise ValueError(f"mesh {name!r}: curvilinear (analytic) meshes are not supported by declib.post yet; "
                         "open the XDMF file of the checkpoint in ParaView instead")
    if geometry not in ("uniform", "rectilinear"):
        raise ValueError(f"mesh {name!r}: only rectilinear geometries are supported")
    uniform = None
    if "uniform" in g.attrs:
        uniform = tuple(u.strip() for u in _str(g.attrs["uniform"]).split(","))
    dim = int(g.attrs["dim"])
    bnd = _str(g.attrs["boundary"]).split(",")
    return MeshData(
        name=name,
        dim=dim,
        cells=tuple(int(v) for v in np.atleast_1d(g.attrs["cells"])),
        lengths=tuple(float(v) for v in np.atleast_1d(g.attrs["lengths"])),
        origin=tuple(float(v) for v in np.atleast_1d(g.attrs["origin"])),
        periodic=tuple(b.strip() == "periodic" for b in bnd),
        mapping=_str(g.attrs["mapping"]),
        uniform=uniform,
    )


def _check_version(h) -> int:
    v = int(h.attrs.get("declib_format_version", 0))
    if v not in SUPPORTED_FORMAT_VERSIONS:
        raise ValueError(f"{h.filename}: checkpoint format version {v} is not supported "
                         f"(this declib.post reads {list(SUPPORTED_FORMAT_VERSIONS)})")
    return v


def _form_group(h, name: str):
    if "forms" not in h or name not in h["forms"]:
        have = sorted(h["forms"]) if "forms" in h else []
        raise KeyError(f"{h.filename} has no form {name!r} (forms: {have})")
    return h["forms"][name]


def _time_index(times: np.ndarray, time: float) -> int:
    tol = 1e-8 * max(1.0, abs(time))
    hits = np.flatnonzero(np.abs(times - time) <= tol)
    if hits.size == 0:
        raise ValueError(f"no step at time {time} (times {times.min()} to {times.max()})")
    return int(hits[0])


def _read_steps(ds, idx: np.ndarray | None) -> np.ndarray:
    """Read the steps ``idx`` of a time-dependent dataset (all with None), only those from disk."""
    if idx is None:
        return ds[...][None]
    if idx.size == 0:
        return np.empty((0,) + ds.shape[1:], dtype=ds.dtype)
    if np.all(np.diff(idx) > 0):
        return ds[list(idx)] if idx.size > 1 else ds[int(idx[0])][None]
    return np.stack([ds[int(i)] for i in idx])


def _orient(raw: np.ndarray, dim: int, rank: int) -> np.ndarray:
    """(steps, z, y, x[, r]) -> (steps, x, y, z, r)."""
    if rank == 1:
        raw = raw[..., None]
    order = (0,) + tuple(range(dim, 0, -1)) + (dim + 1,)
    return np.ascontiguousarray(raw.transpose(order))


def _trim(a: np.ndarray, mesh: MeshData, mask: int, where: str) -> np.ndarray:
    for ax in range(mesh.dim):
        if mesh.periodic[ax] and not (mask >> ax & 1):
            N = mesh.cells[ax]
            first = np.take(a, [0], axis=ax + 1)
            last = np.take(a, [N], axis=ax + 1)
            if not np.allclose(first, last, rtol=1e-12, atol=1e-300):
                warnings.warn(f"{where}: the repeated periodic plane along {'xyz'[ax]} differs from plane 0",
                              RuntimeWarning, stacklevel=3)
            a = np.take(a, np.arange(N), axis=ax + 1)
    return a


def _read_form(h, name: str, step=None, time=None, trim_periodic=True, boundary_data=False,
               allow_boundary_space=False):
    version = _check_version(h)
    g = _form_group(h, name)
    attrs = g.attrs
    mesh_name = _str(attrs["mesh"])
    mesh = _mesh_from_group(mesh_name, h["meshes"][mesh_name])
    is_bspace = int(attrs.get("boundary_space", 0)) == 1
    if is_bspace and not allow_boundary_space:
        raise ValueError(f"{name!r} was saved from a boundary space; use load_boundary_form")
    if not is_bspace and allow_boundary_space:
        raise ValueError(f"{name!r} is not a boundary-space form; use load_form")
    rank = int(attrs["bundle_rank"])
    timed = int(attrs.get("time_dependent", 0)) == 1
    times = None
    idx = None
    if timed:
        all_times = g["time"][...].reshape(-1)
        if time is not None:
            if step is not None:
                raise ValueError("give a step or a time, not both")
            idx = np.array([_time_index(all_times, float(time))])
        else:
            idx = _positions(step, len(all_times))
        times = all_times[idx]
    elif step is not None or time is not None:
        raise ValueError(f"{name!r} was saved without a time; leave step and time out")
    steps = idx if idx is not None else np.zeros(1, dtype=int)
    meta = dict(name=name, mesh=mesh, degree=int(attrs["degree"]), orientation=_str(attrs["orientation"]),
                complex=_str(attrs["complex"]), bundle_rank=rank, times=times, steps=steps,
                bundle_kind=_str(attrs.get("bundle_kind", "scalar")))

    def boundary_rows(values_name, cells_name):
        cells = g[cells_name][...].astype(np.int64)
        vals = _read_steps(g[values_name], idx) if timed else g[values_name][...][None]
        vals = vals.reshape(vals.shape[0], cells.shape[0], rank)
        return BoundaryData(mesh=mesh, cells=cells, values=vals)

    if is_bspace:
        if "values" not in g:  # a boundary space with no cells (fully periodic mesh)
            return meta, BoundaryData(mesh=mesh, cells=np.zeros((0, 4), np.int64),
                                      values=np.zeros((len(steps), 0, rank)))
        return meta, boundary_rows("values", "cells")

    values = {}
    for mask in _cells.storage_strata(mesh.dim, meta["degree"], meta["complex"]):
        sname = _cells.stratum_name(mask, mesh.dim)
        raw = _read_steps(g[sname], idx) if timed else g[sname][...][None]
        a = _orient(raw, mesh.dim, rank)
        if trim_periodic and version in (1, 2):  # both repeat the periodic plane
            a = _trim(a, mesh, mask, f"{os.fspath(h.filename)}:{name}/{sname}")
        values[sname] = a
    bnd = None
    if boundary_data and int(attrs.get("natural_boundary_data", 0)) and "natural_boundary_data" in g:
        bnd = boundary_rows("natural_boundary_data", "natural_boundary_cells")
    return meta, FormData(values=values, boundary=bnd, trimmed=trim_periodic, **meta)


def list_forms(path: str | os.PathLike) -> dict[str, dict]:
    """The forms saved in a checkpoint file, with their attributes.

    The h5py-only counterpart of :meth:`declib.io.CheckpointFile.forms`,
    ``form_type``, ``mesh_of`` and ``times``.

    Returns
    -------
    dict
        Form name to a dictionary with the keys ``mesh``, ``degree``,
        ``orientation``, ``complex``, ``bundle_kind``, ``bundle_rank``,
        ``boundary_space`` (bool), ``steps`` (0 for a form saved without a
        time) and ``times`` (an array, empty without a time).
    """
    h5py = _h5py()
    out = {}
    with h5py.File(path, "r") as h:
        _check_version(h)
        for name, g in (h["forms"].items() if "forms" in h else []):
            a = g.attrs
            times = g["time"][...].reshape(-1) if int(a.get("time_dependent", 0)) else np.zeros(0)
            out[name] = dict(mesh=_str(a["mesh"]), degree=int(a["degree"]), orientation=_str(a["orientation"]),
                             complex=_str(a["complex"]), bundle_kind=_str(a["bundle_kind"]),
                             bundle_rank=int(a["bundle_rank"]), boundary_space=bool(int(a["boundary_space"])),
                             steps=len(times), times=times)
    return out


def load_mesh(path: str | os.PathLike, name: str | None = None) -> MeshData:
    """Read the mesh ``name`` of a checkpoint file (the only mesh when ``name`` is None)."""
    h5py = _h5py()
    with h5py.File(path, "r") as h:
        _check_version(h)
        meshes = sorted(h["meshes"]) if "meshes" in h else []
        if name is None:
            if len(meshes) != 1:
                raise ValueError(f"{path} has meshes {meshes}; name one")
            name = meshes[0]
        if name not in meshes:
            raise KeyError(f"{path} has no mesh {name!r} (meshes: {meshes})")
        return _mesh_from_group(name, h["meshes"][name])


def load_form(path: str | os.PathLike, name: str, step: int | slice | Sequence[int] | None = None, *,
              time: float | None = None, trim_periodic: bool = True, boundary_data: bool = False) -> FormData:
    """Load the form ``name`` of a checkpoint file into NumPy arrays.

    Reads with h5py only: no MPI, PETSc or compiled extension is needed, so
    a file written on a cluster can be read on a laptop. See
    :class:`FormData` for the array layout.

    Parameters
    ----------
    path : str or os.PathLike
        HDF5 file written by :class:`declib.io.CheckpointFile`.
    name : str
        Form name.
    step : int, slice or sequence of int, optional
        Steps of a time series to read (negative values count from the end);
        None reads all of them. Only the requested steps are read from disk.
        Must be None for a form saved without a time.
    time : float, optional
        Read the step saved at this time instead (relative tolerance
        :math:`10^{-8}`, as :meth:`declib.io.CheckpointFile.load_at_time`).
    trim_periodic : bool, default True
        Drop the last plane along every periodic axis a stratum does not
        span: in format version 1 it repeats plane 0. A warning is raised if
        it does not. False keeps the datasets as saved.
    boundary_data : bool, default False
        Also read the natural boundary data saved with the form, if any,
        into :attr:`FormData.boundary`.

    Raises
    ------
    KeyError
        If the file has no form ``name``.
    ValueError
        For a boundary-space form (use :func:`load_boundary_form`), an
        unsupported ``declib_format_version``, or a step or time that does
        not exist.
    """
    h5py = _h5py()
    with h5py.File(path, "r") as h:
        return _read_form(h, name, step, time, trim_periodic, boundary_data)[1]


def load_boundary_form(path: str | os.PathLike, name: str, step: int | slice | Sequence[int] | None = None, *,
                       time: float | None = None) -> tuple[FormData, BoundaryData]:
    """Load a form saved from a boundary space (:cpp:class:`declib::BoundaryFormSpace`).

    Returns
    -------
    meta : FormData
        The form's type, mesh, steps and times, with no domain values.
    data : BoundaryData
        The boundary cells and the values on them.
    """
    h5py = _h5py()
    with h5py.File(path, "r") as h:
        meta, bnd = _read_form(h, name, step, time, allow_boundary_space=True)
    return FormData(values={}, **meta), bnd


class Series:
    """A time series read one step at a time; see :func:`open_series`."""

    def __init__(self, path: str | os.PathLike, name: str, trim_periodic: bool = True, boundary_data: bool = False):
        self._h = _h5py().File(path, "r")
        try:
            g = _form_group(self._h, name)
            _check_version(self._h)
            if not int(g.attrs.get("time_dependent", 0)):
                raise ValueError(f"{name!r} was saved without a time; use load_form")
            self.times = g["time"][...].reshape(-1)
            """Times of all steps."""
        except Exception:
            self._h.close()
            raise
        self.name = name
        self._kw = dict(trim_periodic=trim_periodic, boundary_data=boundary_data)
        self.first = self[0]
        """The first step (gives the mesh and type)."""

    def __len__(self) -> int:
        return len(self.times)

    def __getitem__(self, step: int) -> FormData:
        return _read_form(self._h, self.name, int(step), **self._kw)[1]

    def __iter__(self) -> Iterator[FormData]:
        for s in range(len(self)):
            yield self[s]

    def close(self) -> None:
        """Close the file."""
        self._h.close()

    def __enter__(self) -> Series:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def open_series(path: str | os.PathLike, name: str, *, trim_periodic: bool = True,
                boundary_data: bool = False) -> Series:
    """Open the time series ``name`` for reading one step at a time.

    The file stays open and each ``series[s]`` reads only step ``s`` (a
    :class:`FormData` with one step), so long 3D series need not fit in
    memory. ``len(series)`` and ``series.times`` describe the series. Use as a
    context manager, or call :meth:`Series.close`.
    """
    return Series(path, name, trim_periodic, boundary_data)
