"""Discrete manifolds: topology, grid mapping and geometry combined."""

from __future__ import annotations

from dataclasses import dataclass

from declib import _core
from declib.core import Orientation
from declib.forms import Bundle, FormSpace, FormType
from declib.geometry import Geometry
from declib.mapping import GridMapping
from declib.topology import Topology


@dataclass(frozen=True)
class Connection:
    """The connection a manifold uses for one bundle.

    Mirror of :cpp:class:`declib::Connection`. Every bundle other than a
    custom one gets the trivial connection of the global Cartesian frame
    (:cpp:class:`declib::TrivialConnection`): parallel transport is the
    identity, whatever the geometry.
    """

    bundle: Bundle
    is_trivial: bool
    """Every transport is the identity."""
    is_flat: bool
    """The curvature vanishes, so :math:`d^\\nabla \\circ d^\\nabla = 0`."""


class DiscreteManifold:
    """Topology + grid mapping + geometry.

    Mirror of :cpp:class:`declib::DiscreteManifold`, and the factory for
    form spaces (one cached space per form type).

    Parameters
    ----------
    topology : Topology
        Cell complex.
    geometry : Geometry
        Metric data built on ``topology``.
    mapping : GridMapping, optional
        Where straight and twisted forms live; defaults to
        :meth:`~declib.mapping.GridMapping.straight_on_primal`.
    """

    def __init__(self, topology: Topology, geometry: Geometry,
                 mapping: GridMapping | None = None):
        self.topology = topology
        self.geometry = geometry
        self.mapping = mapping if mapping is not None else GridMapping.straight_on_primal()
        straight_on_primal = self.mapping == GridMapping.straight_on_primal()
        self._impl = _core.DiscreteManifold(topology._impl, geometry._impl, straight_on_primal)
        self._spaces: dict[FormType, FormSpace] = {}
        self._boundary_spaces: dict[FormType, FormSpace] = {}

    @classmethod
    def _from_impl(cls, topology: Topology, geometry: Geometry, mapping: GridMapping, impl) -> DiscreteManifold:
        out = cls.__new__(cls)
        out.topology, out.geometry, out.mapping, out._impl = topology, geometry, mapping, impl
        out._spaces, out._boundary_spaces = {}, {}
        return out

    @property
    def dimension(self) -> int:
        """Topological dimension :math:`n`."""
        return self.topology.dimension

    def space(self, degree: int, orientation: Orientation,
              bundle: Bundle | None = None) -> FormSpace:
        """The cached space of forms of the given type.

        Parameters
        ----------
        degree : int
            Form degree :math:`k`, :math:`0 \\le k \\le n`.
        orientation : Orientation
            Straight or twisted.
        bundle : Bundle, optional
            Fiber; defaults to :meth:`~declib.forms.Bundle.scalar`.
        """
        if not 0 <= degree <= self.dimension:
            raise ValueError(f"degree must be in [0, {self.dimension}], got {degree}")
        ftype = FormType(degree, orientation, bundle if bundle is not None else Bundle.scalar())
        if ftype not in self._spaces:
            b = ftype.bundle
            impl = self._impl.space(degree, orientation.value, b.kind.value, b.rank,
                                    b.fiber_orientation.value)
            self._spaces[ftype] = FormSpace._from_impl(self, ftype, impl)
        return self._spaces[ftype]

    def boundary_space(self, degree: int, orientation: Orientation,
                       bundle: Bundle | None = None) -> FormSpace:
        """The cached space of forms of the given type on the boundary.

        Mirror of :cpp:func:`declib::DiscreteManifold::boundary_space`; see
        :meth:`declib.forms.FormSpace.boundary_space`. Degree
        :math:`0 \\le k \\le n-1`.
        """
        if not 0 <= degree < self.dimension:
            raise ValueError(f"degree must be in [0, {self.dimension - 1}], got {degree}")
        ftype = FormType(degree, orientation, bundle if bundle is not None else Bundle.scalar())
        if ftype not in self._boundary_spaces:
            b = ftype.bundle
            impl = self._impl.boundary_space(degree, orientation.value, b.kind.value, b.rank,
                                             b.fiber_orientation.value)
            self._boundary_spaces[ftype] = FormSpace._from_impl(self, ftype, impl)
        return self._boundary_spaces[ftype]

    def connection(self, bundle: Bundle) -> Connection | None:
        """The connection used for forms valued in ``bundle``.

        Mirror of :cpp:func:`declib::DiscreteManifold::connection`.
        """
        info = self._impl.connection(bundle.kind.value, bundle.rank, bundle.fiber_orientation.value)
        return None if info is None else Connection(bundle, *info)
