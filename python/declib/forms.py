"""Discrete differential forms: types, spaces and elements."""

from __future__ import annotations

import enum
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from declib import _core
from declib.core import Complex, Orientation

if TYPE_CHECKING:
    from declib.manifold import DiscreteManifold


class BundleKind(enum.Enum):
    """Kind of vector bundle. Mirror of :cpp:enum:`declib::BundleKind`."""

    SCALAR = "scalar"
    """Real-valued forms."""
    TRIVIAL = "trivial"
    """:math:`\\mathbb{R}^r` with a global frame."""
    TANGENT = "tangent"
    """Tangent bundle (vector-valued forms)."""
    COTANGENT = "cotangent"
    """Cotangent bundle (covector-valued forms)."""
    CUSTOM = "custom"
    """Any other bundle; needs a connection."""


@dataclass(frozen=True)
class Bundle:
    """The vector bundle a form takes values in. Mirror of :cpp:class:`declib::Bundle`."""

    kind: BundleKind
    """Kind of bundle."""
    rank: int
    """Fiber dimension :math:`r`."""
    fiber_orientation: Orientation = Orientation.STRAIGHT
    """Orientation of the fiber elements."""

    @classmethod
    def scalar(cls) -> Bundle:
        """Real-valued forms."""
        return cls(BundleKind.SCALAR, 1)

    @classmethod
    def trivial(cls, rank: int) -> Bundle:
        """:math:`\\mathbb{R}^r`-valued forms with a global frame."""
        return cls(BundleKind.TRIVIAL, rank)

    @classmethod
    def tangent(cls, n: int) -> Bundle:
        """Tangent-vector valued forms on an :math:`n`-manifold."""
        return cls(BundleKind.TANGENT, n)

    @classmethod
    def cotangent(cls, n: int, fiber_orientation: Orientation = Orientation.STRAIGHT) -> Bundle:
        """Covector valued forms on an :math:`n`-manifold."""
        return cls(BundleKind.COTANGENT, n, fiber_orientation)

    @property
    def is_trivial(self) -> bool:
        """Whether operators can act componentwise."""
        return self.kind in (BundleKind.SCALAR, BundleKind.TRIVIAL)

    def dual(self) -> Bundle:
        """The dual bundle :math:`E^*`: tangent and cotangent swap, others are self-dual.

        Mirror of :cpp:func:`declib::Bundle::dual`.
        """
        swap = {BundleKind.TANGENT: BundleKind.COTANGENT, BundleKind.COTANGENT: BundleKind.TANGENT}
        return Bundle(swap.get(self.kind, self.kind), self.rank, self.fiber_orientation)


@dataclass(frozen=True)
class FormType:
    """Degree, orientation and fiber of a form. Mirror of :cpp:struct:`declib::FormType`."""

    degree: int
    """Form degree :math:`k`."""
    orientation: Orientation = Orientation.STRAIGHT
    """Straight or twisted."""
    bundle: Bundle = field(default_factory=Bundle.scalar)
    """Fiber."""


class FieldKind(enum.Enum):
    r"""How the de Rham map reads a function. Mirror of :cpp:enum:`declib::FieldKind`.

    In 2D a 1-form and an :math:`(n-1)`-form both have degree 1, so the de
    Rham map of a degree-1 form in 2D must be told which is meant. For
    ``ONE_FORM`` and ``N_MINUS_ONE_FORM`` the function returns a vector
    field (:math:`n` components). The unit tangent :math:`t` of an edge
    points along its inner orientation; the unit normal :math:`\nu` of an
    :math:`(n-1)`-cell along its outer orientation, with
    :math:`\nu \wedge t = dx^1 \wedge \dots \wedge dx^n` (in 2D, :math:`t`
    turned clockwise by 90 degrees).
    """

    COMPONENTS = "components"
    r"""Coefficients in the basis :math:`dx^I`. Rejected for degree-1 forms in 2D."""
    ONE_FORM = "one_form"
    r"""A 1-form given by a vector field :math:`u`: :math:`\int_\sigma u \cdot t \, ds`."""
    N_MINUS_ONE_FORM = "n_minus_one_form"
    r"""An :math:`(n-1)`-form given by a vector field :math:`F`: :math:`\int_\sigma F \cdot \nu \, dA`."""


class Side(enum.Enum):
    """Side of a boundary face. Mirror of :cpp:enum:`declib::Side`."""

    LOW = "low"
    """Index 0 along the axis."""
    HIGH = "high"
    """Last index along the axis."""


class BoundaryRegion:
    """A part of the boundary. Mirror of :cpp:class:`declib::BoundaryRegion`.

    Create one with :meth:`all` or :meth:`face`.
    """

    def __init__(self, impl, description: str):
        self._impl, self._description = impl, description

    @classmethod
    def all(cls) -> BoundaryRegion:
        """The whole boundary."""
        return cls(_core.BoundaryRegion.all(), "all")

    @classmethod
    def face(cls, axis: int, side: Side) -> BoundaryRegion:
        """The boundary plane at the low or high end of ``axis``."""
        return cls(_core.BoundaryRegion.face(axis, side is Side.HIGH), f"face({axis}, {side.name})")

    def __repr__(self) -> str:
        return f"BoundaryRegion.{self._description}"


@dataclass(frozen=True)
class EssentialCondition:
    """Prescribed values on a boundary region. Mirror of :cpp:struct:`declib::EssentialCondition`.

    The constrained values become fixed degrees of freedom; see
    :meth:`FormSpace.with_essential` and :func:`declib.operators.apply_essential`.
    """

    region: BoundaryRegion = field(default_factory=BoundaryRegion.all)
    """Where the condition holds."""
    value: Callable | Form | None = None
    """``value(*x)``, as for :meth:`FormSpace.from_function`; or a form of the
    constrained space's :meth:`~FormSpace.boundary_space` (one value per
    primal boundary cell, as :class:`~declib.operators.Trace` gives); ``None``
    means zero."""
    kind: FieldKind = FieldKind.COMPONENTS
    """How ``value`` is read; degree-1 forms in 2D must say, see :class:`FieldKind`."""


class FormSpace:
    """The space of discrete forms of one :class:`FormType`.

    Mirror of :cpp:class:`declib::FormSpace`. Obtain spaces from
    :meth:`declib.manifold.DiscreteManifold.space`; do not construct them
    directly.
    """

    manifold: DiscreteManifold
    """The manifold this space is defined on."""
    type: FormType
    """Type of the forms in this space."""

    @classmethod
    def _from_impl(cls, manifold: DiscreteManifold, ftype: FormType, impl) -> FormSpace:
        space = cls.__new__(cls)
        space.manifold, space.type, space._impl = manifold, ftype, impl
        return space

    @property
    def dm(self):
        """Layout ``petsc4py.PETSc.DM`` (a ``DMStag`` on structured grids)."""
        return self._impl.dm()

    @property
    def global_size(self) -> int:
        """Number of values over all ranks."""
        return self._impl.global_size()

    @property
    def local_size(self) -> int:
        """Number of values owned by this rank."""
        return self._impl.local_size()

    @property
    def complex(self) -> Complex:
        """Complex hosting the forms (see :class:`~declib.mapping.GridMapping`)."""
        return Complex(self._impl.complex())

    @property
    def is_boundary(self) -> bool:
        """True for spaces of forms on the boundary (see :meth:`boundary_space`)."""
        return self._impl.is_boundary()

    def same_type_as(self, other: FormSpace) -> bool:
        """Same manifold and form type, both or neither on the boundary; essential conditions may differ."""
        return (self.manifold is other.manifold and self.type == other.type
                and self.is_boundary == other.is_boundary)

    def dual_space(self) -> FormSpace:
        """The space paired with this one: degree :math:`n-k`, opposite orientation, dual bundle.

        For a boundary space, the boundary space of degree :math:`n-1-k`,
        opposite orientation and dual bundle.
        """
        n = self.manifold.dimension
        t = self.type
        if self.is_boundary:
            return self.manifold.boundary_space(n - 1 - t.degree, t.orientation.opposite(), t.bundle.dual())
        return self.manifold.space(n - t.degree, t.orientation.opposite(), t.bundle.dual())

    def boundary_space(self) -> FormSpace:
        """The space of the same type on the boundary :math:`\\partial M`.

        Mirror of :cpp:func:`declib::FormSpace::boundary_space` (see
        :cpp:class:`declib::BoundaryFormSpace`): one value per primal
        boundary cell for forms hosted on the primal complex (traces), one
        value per boundary dual cell for forms hosted on the dual complex
        (natural boundary data).
        """
        if self.is_boundary:
            raise TypeError("a boundary space has no boundary")
        t = self.type
        return self.manifold.boundary_space(t.degree, t.orientation, t.bundle)

    def zeros(self) -> Form:
        """A new form with all values zero."""
        return Form(self)

    def with_essential(self, conditions: list[EssentialCondition]) -> FormSpace:
        """A copy of this space with essential (Dirichlet-type) conditions added.

        Only forms hosted on the primal complex take essential conditions;
        forms on the dual complex take boundary data through the extended
        dual cells.
        """
        impl = self._impl.with_essential([(c.region._impl, c.value._impl if isinstance(c.value, Form) else c.value,
                                           c.kind.value) for c in conditions])
        space = FormSpace._from_impl(self.manifold, self.type, impl)
        space.essential_conditions = tuple(self.essential_conditions) + tuple(conditions)
        return space

    essential_conditions: tuple[EssentialCondition, ...] = ()
    """Conditions attached with :meth:`with_essential`."""

    def boundary_indices(self, region: BoundaryRegion):
        """Global indices of the values on ``region`` owned by this rank, as a ``petsc4py.PETSc.IS``."""
        return self._impl.boundary_indices(region._impl)

    def from_function(self, omega: Callable, order: int = 4,
                      kind: FieldKind = FieldKind.COMPONENTS) -> Form:
        """A new form holding the de Rham map of ``omega``.

        Mirror of :cpp:func:`declib::FormSpace::from_function`.

        Parameters
        ----------
        omega : callable
            ``omega(*x)`` returns values at the point ``x``, read as
            ``kind``. For ``FieldKind.COMPONENTS`` these are the form's
            components in the basis :math:`dx^{i_1} \\wedge \\dots \\wedge dx^{i_k}`,
            :math:`i_1 < \\dots < i_k`, lexicographically ordered, one
            block of ``rank`` values per basis element for bundle-valued
            forms. A scalar return value is accepted when there is a
            single component.
        order : int, default 4
            Polynomial degree integrated exactly on each cell.
        kind : FieldKind, default FieldKind.COMPONENTS
            How ``omega`` is read. Degree-1 forms in 2D must pass
            ``ONE_FORM`` or ``N_MINUS_ONE_FORM``.
        """
        return Form._from_impl(self, self._impl.from_function(omega, order, kind.value))

    def from_vector_field(self, u: Callable, kind: FieldKind | None = None, order: int = 4) -> Form:
        """A new form holding the smooth vector field ``u``.

        ``u(*x)`` returns the :math:`n` components of the field. A
        vector-valued 0-form stores them at each point, a 1-form stores
        line integrals along edge tangents, and an :math:`(n-1)`-form
        stores fluxes along cell normals. In 2D a degree-1 space must be
        told which with ``kind`` (``FieldKind.ONE_FORM`` or
        ``FieldKind.N_MINUS_ONE_FORM``). Mirror of
        :cpp:func:`declib::FormSpace::from_vector_field`.
        """
        return Form._from_impl(self, self._impl.from_vector_field(u, order, kind.value if kind else ""))


class Form:
    """A discrete form: one fiber value per cell of its space.

    Mirror of :cpp:class:`declib::Form`.

    Parameters
    ----------
    space : FormSpace
        Space of the new (zero) form.
    """

    def __init__(self, space: FormSpace):
        self.space = space
        self._impl = space._impl.create_form()

    @property
    def type(self) -> FormType:
        """Shorthand for ``self.space.type``."""
        return self.space.type

    @property
    def vec(self):
        """Owned values as a ``petsc4py.PETSc.Vec`` (shared, not copied)."""
        return self._impl.global_vec()

    def to_numpy(self):
        """Host copy of the owned values, in the global ``DMStag`` ordering."""
        return self.vec.getArray(readonly=True).copy()

    @classmethod
    def _from_impl(cls, space: FormSpace, impl) -> Form:
        out = cls.__new__(cls)
        out.space = space
        out._impl = impl
        return out

    @classmethod
    def _wrap(cls, space: FormSpace, vec) -> Form:
        """A form that uses the ``petsc4py.PETSc.Vec`` ``vec`` as its values, without copying."""
        out = cls.__new__(cls)
        out.space = space
        out._impl = space._impl.view_of(vec)
        out._vec_ref = vec
        return out

    def copy(self) -> Form:
        """A deep copy in the same space, natural boundary data included."""
        out = Form.__new__(Form)
        out.space = self.space
        out._impl = self._impl.copy()
        return out

    def set_boundary_values(self, region: BoundaryRegion | Form, omega: Callable | None = None,
                            order: int = 4, kind: FieldKind = FieldKind.COMPONENTS) -> None:
        """Prescribe natural boundary data on the extended dual boundary cells.

        Only forms hosted on the dual complex take boundary data. Operators
        applied to this form read it; assembled matrices hold only the
        linear part, see :meth:`boundary_lift`. Two forms:

        - ``set_boundary_values(region, omega, order, kind)``: the de Rham
          map of ``omega`` on the cells in ``region``, read as ``kind`` as
          for :meth:`FormSpace.from_function`;
        - ``set_boundary_values(g)``: ``g`` is a form of
          ``self.space.boundary_space()``; :meth:`boundary_values` gives it
          back.

        Mirror of :cpp:func:`declib::Form::set_boundary_values`.
        """
        if isinstance(region, Form):
            self._impl.set_boundary_values_from(region._impl)
            return
        if omega is None:
            raise TypeError("set_boundary_values needs a region and a function, or a boundary form")
        self._impl.set_boundary_values(region._impl, omega, order, kind.value)

    def boundary_values(self) -> Form:
        """This form on the boundary, in ``self.space.boundary_space()``.

        The trace of a form hosted on the primal complex, or the natural
        boundary data of one hosted on the dual complex. Mirror of
        :cpp:func:`declib::Form::boundary_values`.
        """
        return Form._from_impl(self.space.boundary_space(), self._impl.boundary_values())

    def clear_boundary_values(self) -> None:
        """Reset the natural boundary data to zero."""
        self._impl.clear_boundary_values()

    @property
    def has_boundary_values(self) -> bool:
        """True after :meth:`set_boundary_values`, until :meth:`clear_boundary_values`."""
        return self._impl.has_boundary_values()

    def set_exterior_values(self, omega: Callable | Form, order: int = 4,
                            kind: FieldKind = FieldKind.COMPONENTS) -> None:
        """Prescribe exterior values: inflow data outside a non-periodic grid.

        The de Rham map of ``omega`` (read as ``kind``) on the cells of the
        ghost layers beyond every non-periodic boundary, the outer halves of
        the dual cells cut by it, and the primal cells in a boundary plane.
        The extrusion interior product and :class:`~declib.operators.LieDerivative` read them
        on the upwind side of faces; without them the exterior is zero.
        ``set_exterior_values(f)`` copies those of another form of the same
        space. Mirror of :cpp:func:`declib::Form::set_exterior_values`.
        """
        if isinstance(omega, Form):
            self._impl.set_exterior_values_from(omega._impl)
            return
        self._impl.set_exterior_values(omega, order, kind.value)

    def clear_exterior_values(self) -> None:
        """Reset the exterior values to zero."""
        self._impl.clear_exterior_values()

    @property
    def has_exterior_values(self) -> bool:
        """True after :meth:`set_exterior_values`, until :meth:`clear_exterior_values`."""
        return self._impl.has_exterior_values()

    def boundary_lift(self) -> Form:
        """A form with zero owned values and this form's boundary data."""
        out = Form.__new__(Form)
        out.space = self.space
        out._impl = self._impl.boundary_lift()
        return out

    def copy_boundary_values_from(self, other: Form) -> None:
        """Take the natural boundary data of ``other``, keeping this form's own values.

        Copies only the boundary cells of the ghosted local vector; clears the
        data if ``other`` has none. Raises ``TypeError`` if ``other`` has a
        different type. See :cpp:func:`declib::Form::copy_boundary_values_from`.
        """
        self._impl.copy_boundary_values_from(other._impl)

    def fill(self, a: float) -> Form:
        """Set every value to ``a``."""
        self._impl.fill(a)
        return self

    def axpy(self, a: float, x: Form) -> Form:
        """``self += a * x``."""
        self._impl.axpy(a, x._impl)
        return self

    def norm(self, kind: str = "2") -> float:
        """Euclidean (``"2"``) or max (``"max"``) norm of the coefficient vector."""
        return self._impl.norm2() if kind == "2" else self._impl.norm_max()

    def __iadd__(self, other: Form) -> Form:
        self._impl.axpy(1.0, other._impl)
        return self

    def __isub__(self, other: Form) -> Form:
        self._impl.axpy(-1.0, other._impl)
        return self

    def __imul__(self, a: float) -> Form:
        self._impl.scale(a)
        return self

    # Arithmetic. Sums, differences, negation and scalar multiples are the
    # cochain operations (any degree); products, quotients, powers and sums
    # with a scalar are pointwise (0-forms and n-forms), see declib.pointwise.

    def __add__(self, other) -> Form:
        if isinstance(other, Form):
            return Form._from_impl(self.space, _core.form_add(self._impl, other._impl))
        return Form._from_impl(self.space, _core.form_add_scalar(self._impl, float(other)))

    def __radd__(self, other) -> Form:
        return self.__add__(other)

    def __sub__(self, other) -> Form:
        if isinstance(other, Form):
            return Form._from_impl(self.space, _core.form_subtract(self._impl, other._impl))
        return Form._from_impl(self.space, _core.form_add_scalar(self._impl, -float(other)))

    def __rsub__(self, other) -> Form:
        return (-self).__add__(other)

    def __neg__(self) -> Form:
        return Form._from_impl(self.space, _core.form_scale(-1.0, self._impl))

    def __mul__(self, other) -> Form:
        if isinstance(other, Form):
            from declib import pointwise
            return pointwise._binary("multiply", self, other)
        return Form._from_impl(self.space, _core.form_scale(float(other), self._impl))

    def __rmul__(self, other) -> Form:
        return self.__mul__(other)

    def __truediv__(self, other) -> Form:
        if isinstance(other, Form):
            from declib import pointwise
            return pointwise._binary("divide", self, other)
        return Form._from_impl(self.space, _core.form_scale(1.0 / float(other), self._impl))

    def __rtruediv__(self, other) -> Form:
        from declib import pointwise
        return pointwise._binary("divide", pointwise.constant(self.space, float(other)), self)

    def __pow__(self, other) -> Form:
        from declib import pointwise
        return pointwise.pow(self, other)

    def __rpow__(self, other) -> Form:
        from declib import pointwise
        return pointwise.pow(float(other), self)
