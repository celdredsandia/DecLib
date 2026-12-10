"""Spatially varying material coefficients for the material Hodge star."""

from __future__ import annotations

import enum
from collections.abc import Callable
from typing import TYPE_CHECKING

from declib import _core
from declib.forms import FieldKind, Form

if TYPE_CHECKING:
    from declib.geometry import Geometry
    from declib.io import CheckpointFile
    from declib.manifold import DiscreteManifold


class CoefficientAverage(enum.Enum):
    r"""How a coefficient is averaged over the diamond of a primal–dual pair.

    Mirror of :cpp:enum:`declib::CoefficientAverage`. The diamond of a pair
    is the region spanned by the primal cell :math:`\sigma` and its dual
    cell :math:`\star\sigma`. All averages are second order for smooth
    coefficients.
    """

    POINT = "point"
    r"""The value at the pair centre :math:`\sigma \cap \star\sigma`."""
    ARITHMETIC = "arithmetic"
    """The mean over the diamond."""
    HARMONIC = "harmonic"
    """The harmonic mean over the diamond."""
    LAYERED = "layered"
    """Harmonic along the series cell of the pair (see :class:`MaterialSeries`), of the mean across the other (default)."""


class MaterialSeries(enum.Enum):
    r"""The member of each primal–dual pair along which a coefficient acts in series.

    Mirror of :cpp:enum:`declib::MaterialSeries`. Layered averages are
    harmonic along that member: the straight one for a coefficient that maps
    the straight form to the twisted one (:math:`D = \varepsilon E`), the
    twisted one for a coefficient used through its reciprocal (:math:`H =
    B/\mu` with :math:`B` straight).
    """

    STRAIGHT = "straight"
    """In series along the straight member (default)."""
    TWISTED = "twisted"
    """In series along the twisted member."""


class Material:
    r"""A positive coefficient :math:`w` for the material Hodge star :math:`\star_w = w \star`.

    Mirror of :cpp:class:`declib::Material`. Build one with :meth:`constant`,
    :meth:`from_function`, :meth:`from_cells`, :meth:`from_form` or
    :meth:`from_checkpoint`, then pass it to :class:`~declib.operators.HodgeStar`, or
    a ``{degree: Material}`` dict to :func:`~declib.operators.hodge_laplacian`,
    :func:`~declib.operators.codifferential` and :func:`~declib.operators.mass`.

    A coefficient is a scalar, the :math:`n` diagonal entries of a
    diagonal tensor, or the :math:`n(n+1)/2` entries of the upper triangle of
    a full symmetric positive definite tensor, row by row
    (:math:`K_{11}, K_{12}, K_{22}` in 2D;
    :math:`K_{11}, K_{12}, K_{13}, K_{22}, K_{23}, K_{33}` in 3D). A tensor
    applies to the stars of 1-forms (``reading``
    :attr:`FieldKind.ONE_FORM <declib.forms.FieldKind.ONE_FORM>`) or of
    :math:`(n-1)`-forms (:attr:`FieldKind.N_MINUS_ONE_FORM
    <declib.forms.FieldKind.N_MINUS_ONE_FORM>`). A full tensor couples the
    axes, so only the Galerkin, discrete geometric and metric-averaged stars
    accept it (:class:`~declib.operators.HodgeScheme`).
    """

    _impl: _core.Material

    @classmethod
    def _wrap(cls, impl) -> Material:
        out = cls.__new__(cls)
        out._impl = impl
        return out

    @staticmethod
    def _args(average: CoefficientAverage, reading: FieldKind, order: int, series: MaterialSeries):
        return (average.value, reading.value, order, series.value)

    @classmethod
    def constant(cls, geometry: Geometry, value: float) -> Material:
        """The constant scalar coefficient ``value``."""
        return cls._wrap(_core.material_constant(geometry._impl, value))

    @classmethod
    def from_function(
        cls,
        geometry: Geometry,
        f: Callable[..., float | list[float]],
        components: int = 1,
        average: CoefficientAverage = CoefficientAverage.LAYERED,
        reading: FieldKind = FieldKind.ONE_FORM,
        order: int = 4,
        series: MaterialSeries = MaterialSeries.STRAIGHT,
    ) -> Material:
        """A coefficient given at every point by ``f(x, y, ...)``.

        Parameters
        ----------
        geometry : Geometry
            The geometry the coefficient lives on.
        f : callable
            Returns one value, or ``components`` values for a tensor.
        components : int
            1 (scalar), :math:`n` (diagonal tensor) or :math:`n(n+1)/2`
            (full symmetric tensor, upper triangle row by row).
        average : CoefficientAverage
            Diamond average.
        reading : FieldKind
            Tensor reading, ``ONE_FORM`` or ``N_MINUS_ONE_FORM``.
        order : int
            Quadrature order on each sub-box of a diamond.
        series : MaterialSeries
            Member of each pair the coefficient acts in series along (``LAYERED`` only).
        """
        return cls._wrap(_core.material_from_function(geometry._impl, f, components,
                                                      *cls._args(average, reading, order, series)))

    @classmethod
    def from_cells(
        cls,
        geometry: Geometry,
        f: Callable[..., float | list[float]],
        components: int = 1,
        average: CoefficientAverage = CoefficientAverage.LAYERED,
        reading: FieldKind = FieldKind.ONE_FORM,
        series: MaterialSeries = MaterialSeries.STRAIGHT,
    ) -> Material:
        """A piecewise-constant coefficient: ``f`` at the centre of every primal :math:`n`-cell."""
        return cls._wrap(_core.material_from_cells(geometry._impl, f, components,
                                                   *cls._args(average, reading, 4, series)))

    @classmethod
    def from_form(
        cls,
        geometry: Geometry,
        values: Form,
        average: CoefficientAverage = CoefficientAverage.LAYERED,
        reading: FieldKind = FieldKind.ONE_FORM,
        order: int = 4,
        series: MaterialSeries = MaterialSeries.STRAIGHT,
    ) -> Material:
        """A coefficient from a 0-form, on the mesh of ``geometry`` or a coarser one.

        Dual-hosted values (at cell centres) give a piecewise-constant
        coefficient; primal-hosted values (at vertices) are interpolated
        multilinearly. See :cpp:func:`declib::Material::from_form`.
        """
        return cls._wrap(_core.material_from_form(geometry._impl, values._impl,
                                                  *cls._args(average, reading, order, series)))

    @classmethod
    def from_checkpoint(
        cls,
        geometry: Geometry,
        file: CheckpointFile,
        name: str,
        average: CoefficientAverage = CoefficientAverage.LAYERED,
        reading: FieldKind = FieldKind.ONE_FORM,
        order: int = 4,
        series: MaterialSeries = MaterialSeries.STRAIGHT,
    ) -> Material:
        """Read a coefficient saved as the 0-form ``name`` in ``file`` (see :meth:`from_form`)."""
        return cls._wrap(_core.material_from_checkpoint(geometry._impl, file._impl, name,
                                                        *cls._args(average, reading, order, series)))

    def reciprocal(self) -> Material:
        r"""The material of :math:`1/w`: pair weights exactly :math:`1/\bar w` (the matrix inverse for a full tensor)."""
        return Material._wrap(self._impl.reciprocal())

    def cell_values(self, manifold: DiscreteManifold) -> Form:
        """The coefficient at every cell centre of ``manifold``, as a dual-hosted 0-form."""
        impl = self._impl.cell_values(manifold._impl)
        from declib.core import Complex, Orientation
        from declib.forms import Bundle

        on_dual = manifold.mapping.host(Orientation.STRAIGHT) is Complex.DUAL
        orientation = Orientation.STRAIGHT if on_dual else Orientation.TWISTED
        bundle = Bundle.scalar() if self.components == 1 else Bundle.trivial(self.components)
        return Form._from_impl(manifold.space(0, orientation, bundle), impl)

    def __call__(self, *x: float) -> list[float]:
        """The coefficient at the point ``x`` (not inverted for a reciprocal)."""
        return self._impl.evaluate(list(x))

    @property
    def components(self) -> int:
        """1 for a scalar, :math:`n` for a diagonal tensor, :math:`n(n+1)/2` for a full tensor."""
        return self._impl.components()

    @property
    def is_full_tensor(self) -> bool:
        """True for a full symmetric tensor."""
        return self._impl.is_full_tensor()

    def matrix(self, *x: float) -> list[list[float]]:
        """The :math:`n \\times n` coefficient matrix at the point ``x``, inverted for a reciprocal.

        Scalars give :math:`w I`, diagonal tensors their diagonal matrix.
        Mirror of :cpp:func:`declib::Material::matrix_at`.
        """
        n = len(x)
        K = self._impl.matrix(list(x))
        return [K[i * n:(i + 1) * n] for i in range(n)]

    @property
    def is_piecewise_constant(self) -> bool:
        """True if given per primal :math:`n`-cell."""
        return self._impl.is_piecewise_constant()

    @property
    def average(self) -> CoefficientAverage:
        """The diamond average."""
        return CoefficientAverage(self._impl.average())

    @property
    def name(self) -> str:
        """Short description used in operator names."""
        return self._impl.name()
