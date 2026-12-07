"""Metric data attached to a topology."""

from __future__ import annotations

import enum
from collections.abc import Callable, Sequence

import numpy as np

from declib import _core
from declib.topology import StagTopology


class DualPlacement(enum.Enum):
    """Placement of dual vertices. Mirror of :cpp:enum:`declib::DualPlacement`."""

    CIRCUMCENTRIC = "circumcentric"
    """At circumcentres."""
    BARYCENTRIC = "barycentric"
    """At barycentres."""
    REFERENCE_CENTRE = "reference_centre"
    """At the images of the reference cell centres of a mapped geometry."""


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


def _batched(f: Callable, n: int, per_point: tuple[int, ...]) -> Callable:
    """Wrap ``f`` so that it takes a ``(P, n)`` array and returns ``P * prod(per_point)`` floats."""

    def call(xi):
        out = np.asarray(f(np.asarray(xi, dtype=float).reshape(-1, n)), dtype=float)
        expected = (xi.shape[0],) + per_point
        if out.size != int(np.prod(expected)):
            raise ValueError(f"the function returned shape {out.shape}, expected {expected}")
        return out.reshape(-1)

    return call


class AnalyticGeometry(Geometry):
    """Curvilinear geometry: the image of a rectilinear reference grid under a smooth map.

    Mirror of :cpp:class:`declib::stag::AnalyticGeometry`. The reference grid
    is the one :class:`RectilinearGeometry` would build from ``lengths``,
    ``origin`` and ``uniform``; every primal and dual cell is the image of
    its reference cell under ``map``, so measures and the de Rham maps are
    integrals over reference cells with the Jacobian of the map (the
    tangents and normals of curved cells change from point to point). The
    dual vertex of each element is the image of its reference centre
    (:attr:`DualPlacement.REFERENCE_CENTRE`).

    Parameters
    ----------
    topology : StagTopology
        The structured complex.
    map : callable
        ``map(xi)`` takes a ``(P, n)`` array of reference coordinates and
        returns the ``(P, n)`` physical coordinates. On a periodic axis
        ``a`` it must satisfy ``map(xi + L_a e_a) = map(xi) + s_a`` for a
        constant shift ``s_a``.
    jacobian : callable, optional
        ``jacobian(xi)`` returns the ``(P, n, n)`` Jacobians
        ``J[p, i, a] = d x_i / d xi_a``. Defaults to a sixth-order central
        difference of ``map``.
    lengths, origin : sequence of float, optional
        The reference box; defaults to the unit box at the origin.
    uniform : sequence of str, optional
        The complex with uniform reference cells along each axis, as for
        :class:`RectilinearGeometry`.
    orthogonal : bool, optional
        Declare that the Jacobian has orthogonal columns (a separable
        stretching, say); checked on creation. Only orthogonal geometries
        support the diagonal Hodge star.

    Raises
    ------
    RuntimeError
        If the map reverses orientation at a reference cell centre, is not
        shift periodic on a periodic axis, or is declared orthogonal but is not.
    """

    def __init__(self, topology: StagTopology, map: Callable, jacobian: Callable | None = None,
                 lengths: Sequence[float] | None = None, origin: Sequence[float] | None = None,
                 uniform: Sequence[str] | None = None, orthogonal: bool = False):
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
        self._map, self._jacobian = map, jacobian
        self._impl = _core.AnalyticGeometry(
            topology._impl, _batched(map, n, (n,)),
            None if jacobian is None else _batched(jacobian, n, (n, n)),
            lengths, origin, list(uniform), bool(orthogonal))

    @classmethod
    def _from_impl(cls, topology: StagTopology, impl, map: Callable | None = None,
                   jacobian: Callable | None = None) -> AnalyticGeometry:
        out = cls.__new__(cls)
        out.topology, out._impl = topology, impl
        out._map, out._jacobian = map, jacobian
        return out

    def map(self, xi) -> np.ndarray:
        """Physical coordinates of the reference points ``xi`` (shape ``(P, n)``)."""
        n = self.topology.dimension
        return np.asarray(self._impl.map_points(np.asarray(xi, dtype=float).reshape(-1, n)))

    def jacobian(self, xi) -> np.ndarray:
        """Jacobians ``d x / d xi`` at the reference points ``xi``, shape ``(P, n, n)``."""
        n = self.topology.dimension
        return np.asarray(self._impl.jacobian_points(np.asarray(xi, dtype=float).reshape(-1, n)))

    @property
    def lengths(self) -> tuple[float, ...]:
        """Reference extent :math:`L_a` per axis."""
        return tuple(self._impl.analytic_extent()[0])

    @property
    def origin(self) -> tuple[float, ...]:
        """Low corner of the reference box."""
        return tuple(self._impl.analytic_extent()[1])

    @property
    def uniform(self) -> tuple[str, ...]:
        """The complex with uniform reference cells along each axis (``"primal"`` on periodic axes)."""
        return tuple(self._impl.analytic_extent()[2])

    @property
    def has_jacobian(self) -> bool:
        """Whether a Jacobian was given (``False``: finite differences of the map)."""
        return bool(self._impl.analytic_extent()[3])

    def period_shift(self, axis: int) -> tuple[float, ...]:
        """The shift ``map(xi + L_a e_a) - map(xi)`` of periodic axis ``axis`` (zero otherwise)."""
        return tuple(self._impl.analytic_extent()[4][axis])
