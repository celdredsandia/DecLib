"""Saving and loading meshes and forms in HDF5 files."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager

from declib import _core
from declib.core import Orientation
from declib.forms import Bundle, BundleKind, Form, FormSpace, FormType
from declib.geometry import AnalyticGeometry, PolynomialGeometry, RectilinearGeometry, _batched
from declib.manifold import DiscreteManifold
from declib.mapping import GridMapping
from declib.topology import StagTopology


class CheckpointFile:
    """An HDF5 file holding meshes and forms, through PETSc's HDF5 viewer.

    Mirror of :cpp:class:`declib::CheckpointFile`, usable as a context
    manager. A file holds named meshes and named forms, each on one of the
    meshes. A form is saved once, or as a time series with one step per
    :meth:`save` call that passes a ``time``. Files do not depend on the
    number of MPI ranks. The file layout is described in the user guide
    (*Checkpointing and plotting output*) and in the C++ reference.

    Parameters
    ----------
    path : str
        File name.
    mode : {"r", "w", "a"}, default "r"
        Read an existing file, create a new one (replacing any file at
        ``path``), or append to an existing one (created if missing), which
        continues its time series.
    comm : mpi4py.MPI.Comm or petsc4py.PETSc.Comm, optional
        Communicator; defaults to ``PETSC_COMM_WORLD``.

    Raises
    ------
    RuntimeError
        If DecLib++ was built without HDF5 (see :meth:`available`).

    Examples
    --------
    >>> with CheckpointFile("run.h5", "w") as f:            # doctest: +SKIP
    ...     f.save(M, "mesh")
    ...     for step in range(10):
    ...         f.save(u, "u", time=0.1 * step)
    >>> with CheckpointFile("run.h5") as f:                  # doctest: +SKIP
    ...     M = f.load_manifold("mesh")
    ...     u = f.load(M.space(0, Orientation.STRAIGHT), "u", step=-1)
    """

    def __init__(self, path: str, mode: str = "r", comm=None):
        self._impl = _core.CheckpointFile(str(path), mode, comm)
        self.path = str(path)
        """The file name."""
        self.mode = mode
        """The mode the file was opened with."""
        self._manifolds: dict[str, DiscreteManifold] = {}

    @staticmethod
    def available() -> bool:
        """Whether DecLib++ was built with HDF5 support."""
        return _core.CheckpointFile.available()

    def __enter__(self) -> CheckpointFile:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        """Flush and close the file."""
        self._impl.close()

    @property
    def is_open(self) -> bool:
        """Whether the file is still open."""
        return self._impl.is_open()

    def save(self, obj: DiscreteManifold | Form, name: str, time: float | None = None) -> None:
        """Save a mesh or a form as ``name``.

        Parameters
        ----------
        obj : DiscreteManifold or Form
            A mesh, or a form whose mesh was saved to (or loaded from) this
            file or equals a mesh saved in it.
        name : str
            Name in the file (no ``/``).
        time : float, optional
            For a form: append it as the next step of the time series
            ``name`` at this time. Without a time the form is saved once,
            except inside :meth:`step`, which supplies the step's time.
        """
        if isinstance(obj, DiscreteManifold):
            if time is not None:
                raise TypeError("meshes are saved without a time")
            self._impl.save_manifold(obj._impl, name)
            self._manifolds[name] = obj
        else:
            self._impl.save_form(obj._impl, name, time)

    def begin_step(self, time: float) -> None:
        """Start a step at ``time``: until :meth:`end_step`, :meth:`save` without a time appends at this time."""
        self._impl.begin_step(time)

    def end_step(self) -> None:
        """End the step opened by :meth:`begin_step`."""
        self._impl.end_step()

    @contextmanager
    def step(self, time: float):
        """Context manager around :meth:`begin_step` and :meth:`end_step`.

        >>> with f.step(t):            # doctest: +SKIP
        ...     f.save(u, "u")
        ...     f.save(p, "p")
        """
        self.begin_step(time)
        try:
            yield self
        finally:
            self.end_step()

    def load_manifold(self, name: str, ranks: Sequence[int] | None = None, map: Callable | None = None,
                      jacobian: Callable | None = None) -> DiscreteManifold:
        """Rebuild the mesh saved as ``name``.

        When the communicator has as many ranks as the run that saved the
        mesh, its decomposition is reused; otherwise PETSc chooses one.
        ``ranks`` (ranks per axis) overrides both.

        A mesh with a :class:`~declib.geometry.PolynomialGeometry` comes back
        as the same geometry. A mesh with an
        :class:`~declib.geometry.AnalyticGeometry` comes back as that geometry
        when its ``map`` (and optionally ``jacobian``) is passed again, with
        the signatures of :class:`~declib.geometry.AnalyticGeometry` (the map
        is checked against the saved mesh), and otherwise as the
        :class:`~declib.geometry.PolynomialGeometry` of its checkpoint degree
        (``AnalyticGeometry(checkpoint_degree=...)``, 2 by default: the
        interpolant of its saved coordinates).
        Mirror of :cpp:func:`declib::CheckpointFile::load_manifold`.

        Raises
        ------
        TypeError
            If ``map`` is given for a mesh that is not analytic, or
            ``jacobian`` without ``map``.
        RuntimeError
            If ``map`` does not reproduce the saved mesh.
        """
        n = None
        kind = self._impl.mesh_geometry(name)
        if jacobian is not None and map is None:
            raise TypeError("a Jacobian needs its map")
        if map is not None and kind != "analytic":
            raise TypeError(f"mesh {name!r} is {kind}, not analytic: it is rebuilt without a map")
        if map is not None:
            n = self._impl.mesh_dimension(name)
        topo_impl, geom_impl, man_impl, straight_on_primal = self._impl.load_manifold(
            name, list(ranks or []),
            None if map is None or n is None else _batched(map, n, (n,)),
            None if jacobian is None or n is None else _batched(jacobian, n, (n, n)))
        topo = StagTopology._from_impl(topo_impl)
        if geom_impl.kind() == "analytic":
            geom = AnalyticGeometry._from_impl(topo, geom_impl, map, jacobian)
        elif geom_impl.kind() == "polynomial":
            geom = PolynomialGeometry._from_impl(topo, geom_impl)
        else:
            geom = RectilinearGeometry._from_impl(topo, geom_impl)
        mapping = GridMapping.straight_on_primal() if straight_on_primal else GridMapping.twisted_on_primal()
        M = DiscreteManifold._from_impl(topo, geom, mapping, man_impl)
        self._manifolds[name] = M
        return M

    def load(self, space: FormSpace, name: str, step: int | None = None) -> Form:
        """Load the form ``name`` into a new form of ``space``.

        Parameters
        ----------
        space : FormSpace
            Space of the saved form's type (a boundary space for a saved
            boundary form), on a mesh equal to the saved one.
        name : str
            Form name.
        step : int, optional
            Step of a time series; negative values count from the end.
            Defaults to the last step. Must be ``None`` for a form saved
            without a time.
        """
        return Form._from_impl(space, self._impl.load(space._impl, name, step))

    def load_at_time(self, space: FormSpace, name: str, time: float) -> Form:
        """Load the step of the time series ``name`` saved at ``time`` (relative tolerance :math:`10^{-8}`)."""
        return Form._from_impl(space, self._impl.load_at_time(space._impl, name, time))

    def truncate(self, name: str, steps: int) -> None:
        """Keep only the first ``steps`` steps of the time series ``name`` (for a restart)."""
        self._impl.truncate(name, steps)

    def manifolds(self) -> list[str]:
        """Names of the saved meshes, sorted."""
        return list(self._impl.manifolds())

    def forms(self) -> list[str]:
        """Names of the saved forms, sorted."""
        return list(self._impl.forms())

    def form_type(self, name: str) -> FormType:
        """:class:`~declib.forms.FormType` of the saved form ``name``."""
        degree, orientation, kind, rank, fiber = self._impl.form_type(name)
        return FormType(degree, Orientation(orientation), Bundle(BundleKind(kind), rank, Orientation(fiber)))

    def is_boundary_form(self, name: str) -> bool:
        """Whether ``name`` was saved from a boundary space."""
        return self._impl.is_boundary_form(name)

    def mesh_of(self, name: str) -> str:
        """Name of the mesh of the saved form ``name``."""
        return self._impl.mesh_of(name)

    def mesh_geometry(self, name: str) -> str:
        """Geometry kind of the saved mesh ``name``: ``"rectilinear"``, ``"analytic"`` or ``"polynomial"``.

        Mirror of :cpp:func:`declib::CheckpointFile::mesh_geometry`.
        """
        return self._impl.mesh_geometry(name)

    def steps(self, name: str) -> int:
        """Number of steps of the time series ``name``; 0 for a form saved without a time."""
        return self._impl.steps(name)

    def times(self, name: str) -> list[float]:
        """Times of the steps of ``name``; empty for a form saved without a time."""
        return list(self._impl.times(name))

    def write_xdmf(self, path: str) -> None:
        """Write an XDMF file at ``path`` describing the plottable forms, for ParaView and VisIt.

        See :cpp:func:`declib::CheckpointFile::write_xdmf`: 0-forms,
        :math:`n`-forms and proxies (:class:`~declib.operators.ProxyReconstruction`)
        on 2D and 3D meshes, with a temporal collection for time series.
        """
        self._impl.write_xdmf(str(path))
