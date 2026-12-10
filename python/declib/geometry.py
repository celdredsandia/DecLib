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


class AxisLayout(str, enum.Enum):
    """Layout of the cells along a non-periodic axis.

    Mirror of :cpp:enum:`declib::stag::AxisLayout` (see
    :cpp:struct:`declib::stag::AxisGrid` for the positions). Ignored on
    periodic axes. Members compare equal to their string values, which
    geometry constructors also accept.
    """

    UNIFORM_PRIMAL = "uniform_primal"
    """Uniform primal cells; the dual cells crossing the walls are half cells."""
    UNIFORM_DUAL = "uniform_dual"
    """Uniform dual cells; the primal cells at the walls are :math:`3h/2` wide."""
    SHIFTED_DUAL = "shifted_dual"
    """Uniform primal cells, the first two dual vertices next to each wall moved
    (to :math:`\\sqrt3/6\\,h` and :math:`(47/24 - \\sqrt3/6)\\,h`), for
    high-order Hodge star closures."""
    SHIFTED_BOTH = "shifted_both"
    """The first dual vertex (:math:`\\sqrt3/6\\,h`) and the first interior primal
    vertex (:math:`25(9 + \\sqrt3)/312\\,h`) next to each wall moved, for
    high-order Hodge star closures."""


def _layouts(n: int, layout) -> list[str]:
    layout = tuple(layout) if layout is not None else (AxisLayout.UNIFORM_PRIMAL,) * n
    if len(layout) != n:
        raise ValueError(f"layout needs {n} entries")
    try:
        return [AxisLayout(u).value for u in layout]
    except ValueError:
        raise ValueError(f"layout entries must be AxisLayout values, not {layout!r}") from None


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
    cells at the walls of a non-periodic axis), :math:`h_a = L_a / (N_a + 1)`
    with uniform dual cells (boundary elements of :math:`3h_a/2`), or
    :math:`h_a = L_a / N_a` with the vertices next to the walls moved
    (:class:`AxisLayout`), independent of the other axes; equal spacings
    give the uniform grid.

    Parameters
    ----------
    topology : StagTopology
        The structured complex.
    lengths : sequence of float, optional
        Domain extent per axis; defaults to the unit box.
    origin : sequence of float, optional
        Low corner; defaults to the origin.
    layout : sequence of AxisLayout or str, optional
        The layout along each axis; defaults to
        :attr:`AxisLayout.UNIFORM_PRIMAL` everywhere. Ignored on periodic
        axes. The shifted layouts need at least 6 cells along the axis.
    """

    def __init__(self, topology: StagTopology, lengths: Sequence[float] | None = None,
                 origin: Sequence[float] | None = None, layout: Sequence[AxisLayout | str] | None = None):
        n = topology.dimension
        lengths = tuple(lengths) if lengths is not None else (1.0,) * n
        origin = tuple(origin) if origin is not None else (0.0,) * n
        if len(lengths) != n or len(origin) != n:
            raise ValueError(f"lengths and origin need {n} entries")
        self.topology = topology
        self._impl = _core.RectilinearGeometry(topology._impl, lengths, origin, _layouts(n, layout))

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
    def layout(self) -> tuple[AxisLayout, ...]:
        """The layout along each axis (:attr:`AxisLayout.UNIFORM_PRIMAL` on periodic axes)."""
        return tuple(AxisLayout(u) for u in self._impl.rectilinear_extent()[2])


def _batched(f: Callable, n: int, per_point: tuple[int, ...]) -> Callable:
    """Wrap ``f`` so that it takes a ``(P, n)`` array and returns ``P * prod(per_point)`` floats."""

    def call(xi):
        out = np.asarray(f(np.asarray(xi, dtype=float).reshape(-1, n)), dtype=float)
        expected = (xi.shape[0],) + per_point
        if out.size != int(np.prod(expected)):
            raise ValueError(f"the function returned shape {out.shape}, expected {expected}")
        return out.reshape(-1)

    return call


def _reference_options(topology: StagTopology, lengths, origin, layout, placement):
    n = topology.dimension
    lengths = tuple(lengths) if lengths is not None else (1.0,) * n
    origin = tuple(origin) if origin is not None else (0.0,) * n
    if len(lengths) != n or len(origin) != n:
        raise ValueError(f"lengths and origin need {n} entries")
    layout = _layouts(n, layout)
    placement = DualPlacement(placement)
    if placement not in (DualPlacement.REFERENCE_CENTRE, DualPlacement.BARYCENTRIC):
        raise ValueError("dual_placement must be REFERENCE_CENTRE or BARYCENTRIC")
    return lengths, origin, layout, placement.value


class MappedGeometry(Geometry):
    """A curvilinear geometry: the image of a rectilinear reference grid under a map.

    Mirror of :cpp:class:`declib::stag::GridMappedGeometry`. The reference
    grid is the one :class:`RectilinearGeometry` would build from ``lengths``,
    ``origin`` and ``layout``; every primal cell is the image of its
    reference cell, so measures and the de Rham maps are integrals over
    reference cells with the Jacobian of the map (the tangents and normals
    of curved cells change from point to point). Dual vertices are the
    images of the reference centres (:attr:`DualPlacement.REFERENCE_CENTRE`,
    the default) or the barycentres of the curved cells
    (:attr:`DualPlacement.BARYCENTRIC`). Build one with
    :class:`AnalyticGeometry`, :class:`PolynomialGeometry` or
    :func:`VertexGeometry`.
    """

    def map(self, xi) -> np.ndarray:
        """Physical coordinates of the reference points ``xi`` (shape ``(P, n)``)."""
        n = self.topology.dimension
        return np.asarray(self._impl.map_points(np.asarray(xi, dtype=float).reshape(-1, n)))

    def jacobian(self, xi) -> np.ndarray:
        """Jacobians ``d x / d xi`` at the reference points ``xi``, shape ``(P, n, n)``."""
        n = self.topology.dimension
        return np.asarray(self._impl.jacobian_points(np.asarray(xi, dtype=float).reshape(-1, n)))

    def grid_jacobian(self, xi) -> np.ndarray:
        """Jacobians at the reference points ``xi`` that are smooth from one grid point to the next, shape ``(P, n, n)``.

        Mirror of :cpp:func:`declib::stag::GridMappedGeometry::grid_jacobian`:
        :meth:`jacobian` for an :class:`AnalyticGeometry`; for a
        :class:`PolynomialGeometry`, whose Jacobian jumps between elements,
        sixth-order differences of the map along the reference axes. The
        interior product and :class:`~declib.operators.VelocityGradient`
        convert velocities with it.
        """
        n = self.topology.dimension
        return np.asarray(self._impl.grid_jacobian_points(np.asarray(xi, dtype=float).reshape(-1, n)))

    @property
    def lengths(self) -> tuple[float, ...]:
        """Reference extent :math:`L_a` per axis."""
        return tuple(self._impl.mapped_extent()[0])

    @property
    def origin(self) -> tuple[float, ...]:
        """Low corner of the reference box."""
        return tuple(self._impl.mapped_extent()[1])

    @property
    def layout(self) -> tuple[AxisLayout, ...]:
        """The layout of the reference cells along each axis (:attr:`AxisLayout.UNIFORM_PRIMAL` on periodic axes)."""
        return tuple(AxisLayout(u) for u in self._impl.mapped_extent()[2])

    def period_shift(self, axis: int) -> tuple[float, ...]:
        """The shift ``map(xi + L_a e_a) - map(xi)`` of periodic axis ``axis`` (zero otherwise)."""
        return tuple(self._impl.mapped_extent()[4][axis])

    @property
    def reference_geometry(self) -> RectilinearGeometry:
        """The reference grid as a :class:`RectilinearGeometry` on the same topology.

        Mirror of :cpp:func:`declib::stag::GridMappedGeometry::reference_geometry`:
        its measures are those of the reference cells, on which the extrusion
        interior product runs.
        """
        return RectilinearGeometry._from_impl(self.topology, self._impl.reference_geometry())


class AnalyticGeometry(MappedGeometry):
    """Curvilinear geometry: the image of a rectilinear reference grid under a smooth map.

    Mirror of :cpp:class:`declib::stag::AnalyticGeometry` (see
    :class:`MappedGeometry` for what is shared by every mapped geometry).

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
    layout : sequence of AxisLayout or str, optional
        The layout of the reference cells along each axis, as for
        :class:`RectilinearGeometry`.
    orthogonal : bool, optional
        Declare that the Jacobian has orthogonal columns (a separable
        stretching, say); checked on creation. Only orthogonal geometries
        support the diagonal Hodge star.
    dual_placement : DualPlacement, optional
        :attr:`DualPlacement.REFERENCE_CENTRE` (default) or
        :attr:`DualPlacement.BARYCENTRIC`.
    checkpoint_degree : int, optional
        Degree (2 to 5, default 2) of the CG interpolant a checkpoint stores
        for reloading the mesh without its map. Above 2 the file also holds
        the :class:`PolynomialGeometry` nodes of that degree, so a reloaded
        mesh keeps the accuracy of the order-6 Galerkin star.

    Raises
    ------
    RuntimeError
        If the map reverses orientation at a reference cell centre, is not
        shift periodic on a periodic axis, is declared orthogonal but is not,
        or the checkpoint degree is outside 2 to 5.
    """

    def __init__(self, topology: StagTopology, map: Callable, jacobian: Callable | None = None,
                 lengths: Sequence[float] | None = None, origin: Sequence[float] | None = None,
                 layout: Sequence[AxisLayout | str] | None = None, orthogonal: bool = False,
                 dual_placement: DualPlacement | str = DualPlacement.REFERENCE_CENTRE, checkpoint_degree: int = 2):
        n = topology.dimension
        lengths, origin, layout, placement = _reference_options(topology, lengths, origin, layout, dual_placement)
        self.topology = topology
        self._map, self._jacobian = map, jacobian
        self._impl = _core.AnalyticGeometry(
            topology._impl, _batched(map, n, (n,)),
            None if jacobian is None else _batched(jacobian, n, (n, n)),
            lengths, origin, layout, bool(orthogonal), placement, int(checkpoint_degree))

    @classmethod
    def _from_impl(cls, topology: StagTopology, impl, map: Callable | None = None,
                   jacobian: Callable | None = None) -> AnalyticGeometry:
        out = cls.__new__(cls)
        out.topology, out._impl = topology, impl
        out._map, out._jacobian = map, jacobian
        return out

    @property
    def has_jacobian(self) -> bool:
        """Whether a Jacobian was given (``False``: finite differences of the map)."""
        return bool(self._impl.mapped_extent()[3])

    @property
    def checkpoint_degree(self) -> int:
        """Degree of the CG interpolant a checkpoint stores for reloading without the map."""
        return int(self._impl.mapped_extent()[5])

    @classmethod
    def separable(cls, topology: StagTopology, maps: Sequence[Callable[[float], float]],
                  derivatives: Sequence[Callable[[float], float]] | None = None,
                  lengths: Sequence[float] | None = None, origin: Sequence[float] | None = None,
                  layout: Sequence[AxisLayout | str] | None = None,
                  dual_placement: DualPlacement | str = DualPlacement.REFERENCE_CENTRE) -> AnalyticGeometry:
        """A separable map ``x_a = f_a(xi_a)``: a stretched rectilinear grid.

        Mirror of :cpp:func:`declib::stag::AnalyticGeometry::separable`. The
        map is declared orthogonal (the diagonal Hodge star applies, with
        materials), its measures are exact products of the 1D lengths
        ``f_a(xi_1) - f_a(xi_0)``, and checkpoints write its vertex planes.

        Parameters
        ----------
        topology : StagTopology
            The structured complex.
        maps : sequence of callable
            One increasing scalar function ``f_a(t)`` per axis, called once per
            point. On a periodic axis ``f_a(t + L_a) - f_a(t)`` must be constant.
        derivatives : sequence of callable, optional
            Their derivatives; default: sixth-order central differences.
        lengths, origin, layout, dual_placement
            As for :class:`AnalyticGeometry`.

        Raises
        ------
        RuntimeError
            If a function is not increasing at a reference cell centre, or as
            :class:`AnalyticGeometry`.
        """
        n = topology.dimension
        if len(maps) != n:
            raise ValueError(f"give one function per axis ({n})")
        lengths, origin, layout, placement = _reference_options(topology, lengths, origin, layout, dual_placement)
        impl = _core.SeparableGeometry(topology._impl, list(maps), [] if derivatives is None else list(derivatives),
                                       lengths, origin, layout, placement)
        return cls._from_impl(topology, impl)

    @property
    def is_separable(self) -> bool:
        """Whether the map was built by :meth:`separable`."""
        return self._impl.separable_planes() is not None

    def vertex_planes(self, axis: int) -> np.ndarray:
        """The physical coordinates of the vertex planes along ``axis`` of a separable map.

        Mirror of :cpp:func:`declib::stag::AnalyticGeometry::vertex_planes`.

        Raises
        ------
        ValueError
            If the map is not separable.
        """
        planes = self._impl.separable_planes()
        if planes is None:
            raise ValueError("the map is not separable")
        return np.asarray(planes[axis])


class PolynomialGeometry(MappedGeometry):
    """Curvilinear geometry from continuous piecewise-polynomial (CG) coordinates of degree 1 to 5.

    Mirror of :cpp:class:`declib::stag::PolynomialGeometry`: on each primal
    :math:`n`-cell the map is the tensor-product Lagrange interpolant of
    its nodes (equispaced for degrees 1 and 2, Gauss–Lobatto for degrees 3
    to 5), continuous across cells. Coordinates of degree :math:`p`
    represent a smooth domain to :math:`O(h^{p+1})`, so degrees 4 and 5
    match the order-6 Galerkin star (:meth:`~declib.operators.HodgeOptions.mgd`). The node grid has :math:`pN_a + 1` nodes along
    axis ``a``, including the last plane of a periodic axis, which must be
    the first one shifted by a constant vector (zero for a closed grid).
    Beyond a wall the map is extended by point reflection.

    Give either ``nodes`` or ``map``.

    Parameters
    ----------
    topology : StagTopology
        The structured complex.
    nodes : numpy.ndarray, optional
        Node coordinates of shape ``(n_x, n_y[, n_z], n)`` (``indexing="ij"``),
        at the reference positions :meth:`reference_nodes` gives.
    map : callable, optional
        A batched map as for :class:`AnalyticGeometry`, interpolated at the
        nodes (polynomials of the degree are reproduced exactly).
    degree : int, optional
        1 to 5 (default 2).
    lengths, origin : sequence of float, optional
        The reference box; defaults to the unit box at the origin.
    layout : sequence of AxisLayout or str, optional
        The layout of the reference cells along each axis, as for
        :class:`RectilinearGeometry`.
    dual_placement : DualPlacement, optional
        :attr:`DualPlacement.REFERENCE_CENTRE` (default) or
        :attr:`DualPlacement.BARYCENTRIC`.

    Notes
    -----
    A CG interpolant is never orthogonal (its cells are orthogonal only up to
    the interpolation error), so it takes the Galerkin, discrete geometric or
    metric-averaged Hodge star; declare an orthogonal map as an
    :class:`AnalyticGeometry`.

    Raises
    ------
    RuntimeError
        For a bad degree or node count, a periodic axis whose last node plane
        is not a shifted copy of the first, or orientation-reversing nodes.
    """

    def __init__(self, topology: StagTopology, nodes=None, map: Callable | None = None, degree: int = 2,
                 lengths: Sequence[float] | None = None, origin: Sequence[float] | None = None,
                 layout: Sequence[AxisLayout | str] | None = None,
                 dual_placement: DualPlacement | str = DualPlacement.REFERENCE_CENTRE):
        n = topology.dimension
        if (nodes is None) == (map is None):
            raise ValueError("give either nodes or map")
        lengths, origin, layout, placement = _reference_options(topology, lengths, origin, layout, dual_placement)
        flat = None
        if nodes is not None:
            arr = np.asarray(nodes, dtype=float)
            if arr.ndim != n + 1 or arr.shape[-1] != n:
                raise ValueError(f"nodes must have shape (n_x, ..., {n}) with {n} grid axes")
            flat = np.ascontiguousarray(np.transpose(arr, tuple(range(n - 1, -1, -1)) + (n,))).reshape(-1)
        self.topology = topology
        self._impl = _core.PolynomialGeometry(
            topology._impl, flat, None if map is None else _batched(map, n, (n,)), int(degree),
            lengths, origin, layout, placement)

    @classmethod
    def _from_impl(cls, topology: StagTopology, impl) -> PolynomialGeometry:
        out = cls.__new__(cls)
        out.topology, out._impl = topology, impl
        return out

    @staticmethod
    def reference_nodes(topology: StagTopology, degree: int = 2, lengths: Sequence[float] | None = None,
                        origin: Sequence[float] | None = None,
                        layout: Sequence[AxisLayout | str] | None = None) -> tuple[np.ndarray, ...]:
        """Reference positions of the nodes along each axis, for a geometry built with these options."""
        lengths, origin, layout, _ = _reference_options(topology, lengths, origin, layout, "reference_centre")
        return tuple(np.asarray(r) for r in
                     _core.polynomial_reference_nodes(topology._impl, int(degree), lengths, origin, layout))

    @property
    def degree(self) -> int:
        """Polynomial degree of the coordinates."""
        return int(self._impl.polynomial_info()[0])

    @property
    def nodes(self) -> np.ndarray:
        """Node coordinates, shape ``(n_x, n_y[, n_z], n)``."""
        return np.asarray(self._impl.polynomial_info()[1])


def VertexGeometry(topology: StagTopology, vertices, lengths: Sequence[float] | None = None,  # noqa: N802
                   origin: Sequence[float] | None = None, layout: Sequence[AxisLayout | str] | None = None,
                   dual_placement: DualPlacement | str = DualPlacement.REFERENCE_CENTRE) -> PolynomialGeometry:
    """Geometry from vertex coordinates: a :class:`PolynomialGeometry` of degree 1.

    Mirror of :cpp:struct:`declib::stag::VertexGeometry`. Cells are
    multilinear in reference coordinates (straight edges; bilinear faces in
    3D), so the grid is watertight.

    Parameters
    ----------
    topology : StagTopology
        The structured complex.
    vertices : numpy.ndarray
        Vertex coordinates of shape ``(N_x + 1, N_y + 1[, N_z + 1], n)``
        (``indexing="ij"``), including the last plane of a periodic axis.
    lengths, origin, layout, dual_placement
        As for :class:`AnalyticGeometry` (multilinear cells are never declared orthogonal).
    """
    return PolynomialGeometry(topology, nodes=vertices, degree=1, lengths=lengths, origin=origin, layout=layout,
                              dual_placement=dual_placement)
