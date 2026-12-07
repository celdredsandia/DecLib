"""Metric data attached to a topology."""

from __future__ import annotations

import enum
from collections.abc import Sequence

from declib import _core
from declib.topology import StagTopology


class DualPlacement(enum.Enum):
    """Placement of dual vertices. Mirror of :cpp:enum:`declib::DualPlacement`."""

    CIRCUMCENTRIC = "circumcentric"
    """At circumcentres."""
    BARYCENTRIC = "barycentric"
    """At barycentres."""


class Geometry:
    """Abstract metric data on a topology.

    Python mirror of :cpp:class:`declib::Geometry`: coordinates, dual vertex
    placement and cell measures. Metric-free operators never read it.
    """

    _impl: _core.Geometry

    @property
    def dual_placement(self) -> DualPlacement:
        """Placement of dual vertices."""
        return DualPlacement(self._impl.dual_placement())

    @property
    def is_orthogonal(self) -> bool:
        """Whether the metric is diagonal in the grid frame."""
        return self._impl.is_orthogonal()


class RectilinearGeometry(Geometry):
    """Cartesian geometry with its own uniform spacing along each axis.

    Mirror of :cpp:class:`declib::stag::RectilinearGeometry`. Axis ``a`` has
    spacing :math:`h_a = L_a / N_a` with uniform primal cells (half dual
    cells at the walls of a non-periodic axis), or :math:`h_a = L_a / (N_a + 1)`
    with uniform dual cells (boundary elements of :math:`3h_a/2`),
    independent of the other axes; equal spacings give the uniform grid.

    Parameters
    ----------
    topology : StagTopology
        The structured complex.
    lengths : sequence of float, optional
        Domain extent per axis; defaults to the unit box.
    origin : sequence of float, optional
        Low corner; defaults to the origin.
    uniform : sequence of str, optional
        The complex with uniform cells along each axis, ``"primal"`` or
        ``"dual"``; defaults to ``"primal"`` everywhere. Ignored on periodic
        axes. The interior product, proxies and the velocity gradient raise
        :class:`TypeError` on meshes with ``"dual"`` on a non-periodic axis
        (not implemented yet).
    """

    def __init__(self, topology: StagTopology, lengths: Sequence[float] | None = None,
                 origin: Sequence[float] | None = None, uniform: Sequence[str] | None = None):
        n = topology.dimension
        lengths = tuple(lengths) if lengths is not None else (1.0,) * n
        origin = tuple(origin) if origin is not None else (0.0,) * n
        uniform = tuple(uniform) if uniform is not None else ("primal",) * n
        if len(lengths) != n or len(origin) != n or len(uniform) != n:
            raise ValueError(f"lengths, origin and uniform need {n} entries")
        for u in uniform:
            if u not in ("primal", "dual"):
                raise ValueError(f"uniform entries must be 'primal' or 'dual', not {u!r}")
        self.topology = topology
        self._impl = _core.RectilinearGeometry(topology._impl, lengths, origin, list(uniform))

    @classmethod
    def _from_impl(cls, topology: StagTopology, impl) -> RectilinearGeometry:
        out = cls.__new__(cls)
        out.topology, out._impl = topology, impl
        return out

    def spacing(self, axis: int) -> float:
        """Width :math:`h_a` of the uniform cells along ``axis``."""
        return self._impl.spacing(axis)

    @property
    def lengths(self) -> tuple[float, ...]:
        """Domain extent :math:`L_a` per axis."""
        return tuple(self._impl.rectilinear_extent()[0])

    @property
    def origin(self) -> tuple[float, ...]:
        """Low corner of the domain."""
        return tuple(self._impl.rectilinear_extent()[1])

    @property
    def uniform(self) -> tuple[str, ...]:
        """The complex with uniform cells along each axis (``"primal"`` on periodic axes)."""
        return tuple(self._impl.rectilinear_extent()[2])
