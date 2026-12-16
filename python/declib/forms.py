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
    codifferential_value: Callable | None = None
    """:math:`\\mathrm{tr}\\,\\delta_w u`, a :math:`(k-1)`-form of the same orientation,
    read by :func:`declib.operators.hodge_laplacian` of an expression; ``None``
    means zero. Only for :math:`k \\ge 1`."""
    codifferential_kind: FieldKind = FieldKind.COMPONENTS
    """How ``codifferential_value`` is read."""


@dataclass
class NaturalCondition:
    """Data on the extended dual boundary cells of the forms of the Hodge Laplacian.

    Mirror of :cpp:struct:`declib::NaturalCondition`. For a :math:`k`-form
    :math:`u` hosted on the primal complex the data are
    :math:`\\mathrm{tr}\\star_w u` (``star_value``, an :math:`(n-k)`-form of the
    opposite orientation) and :math:`\\mathrm{tr}\\star_w du`
    (``star_derivative_value``); for :math:`u` hosted on the dual complex,
    :math:`\\mathrm{tr}\\,u` (``value``, written into the solution by
    :class:`~declib.solvers.LinearSolver`) and :math:`\\mathrm{tr}\\,\\delta_w u`
    (``codifferential_value``). Functions are read as by
    :meth:`FormSpace.from_function`; ``None`` means zero. Attach with
    :meth:`FormSpace.with_natural`; :func:`declib.operators.hodge_laplacian`
    and :func:`declib.operators.codifferential` of an expression read them.
    """

    region: BoundaryRegion = field(default_factory=BoundaryRegion.all)
    """Where the condition holds."""
    star_value: Callable | None = None
    """:math:`\\mathrm{tr}\\star_w u` (primal complex, :math:`k \\ge 1`)."""
    star_kind: FieldKind = FieldKind.COMPONENTS
    """How ``star_value`` is read."""
    star_derivative_value: Callable | None = None
    """:math:`\\mathrm{tr}\\star_w du` (primal complex, :math:`k < n`)."""
    star_derivative_kind: FieldKind = FieldKind.COMPONENTS
    """How ``star_derivative_value`` is read."""
    value: Callable | None = None
    """:math:`\\mathrm{tr}\\,u` (dual complex, :math:`k < n`)."""
    kind: FieldKind = FieldKind.COMPONENTS
    """How ``value`` is read."""
    codifferential_value: Callable | None = None
    """:math:`\\mathrm{tr}\\,\\delta_w u` (dual complex, :math:`k \\ge 1`)."""
    codifferential_kind: FieldKind = FieldKind.COMPONENTS
    """How ``codifferential_value`` is read."""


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

    @property
    def is_global(self) -> bool:
        """True for spaces of numbers shared by all ranks (:class:`GlobalSpace`)."""
        return self._impl.is_global()

    def same_type_as(self, other: FormSpace) -> bool:
        """Same manifold and form type, both or neither on the boundary (and global); essential conditions may differ."""
        return (self.manifold is other.manifold and self.type == other.type
                and self.is_boundary == other.is_boundary and self.is_global == other.is_global)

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
                                           c.kind.value, c.codifferential_value, c.codifferential_kind.value)
                                          for c in conditions])
        space = FormSpace._from_impl(self.manifold, self.type, impl)
        space.essential_conditions = tuple(self.essential_conditions) + tuple(conditions)
        space.natural_conditions = tuple(self.natural_conditions)
        return space

    essential_conditions: tuple[EssentialCondition, ...] = ()
    """Conditions attached with :meth:`with_essential`."""

    def with_natural(self, conditions: list[NaturalCondition]) -> FormSpace:
        """A copy of this space with natural conditions (boundary data) added.

        Mirror of :cpp:func:`declib::FormSpace::with_natural`. Raises
        ``TypeError`` for a field that does not fit the complex hosting the
        forms or their degree, a periodic axis, or a region overlapping an
        essential condition.
        """
        impl = self._impl.with_natural([(c.region._impl, c.star_value, c.star_kind.value, c.star_derivative_value,
                                         c.star_derivative_kind.value, c.value, c.kind.value, c.codifferential_value,
                                         c.codifferential_kind.value) for c in conditions])
        space = FormSpace._from_impl(self.manifold, self.type, impl)
        space.essential_conditions = tuple(self.essential_conditions)
        space.natural_conditions = tuple(self.natural_conditions) + tuple(conditions)
        return space

    natural_conditions: tuple[NaturalCondition, ...] = ()
    """Conditions attached with :meth:`with_natural`."""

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


class GlobalSpace(FormSpace):
    r"""The space of ``k`` real numbers, stored on rank 0: scalar parameters as forms and graph leaves.

    Mirror of :cpp:class:`declib::GlobalSpace`. Its forms are vectors of global size ``k`` that rank 0
    owns; they join :class:`MultiFormSpace` with field spaces and are arguments and parameters of
    expression graphs. Inside a graph, :func:`~declib.composed.component` gives number ``j`` as a
    :class:`~declib.composed.ScalarExpr`, which scales forms and enters functionals, so tangents,
    adjoints and second-order adjoints are taken in the numbers as in fields. The space is its own dual
    space (the pairing is the Euclidean dot product). The forms have no geometry: boundary spaces,
    boundary conditions, :meth:`FormSpace.from_function` and the operators of the complex raise ``TypeError``.
    Write values collectively (:meth:`form`, or ``setValues`` followed by the assembly on every rank).

    Parameters
    ----------
    manifold : DiscreteManifold
        The manifold whose communicator holds the numbers.
    k : int
        The number of values.
    """

    def __init__(self, manifold: DiscreteManifold, k: int):
        self.manifold = manifold
        self.size = k
        self.type = FormType(0, Orientation.STRAIGHT, Bundle.scalar() if k == 1 else Bundle.trivial(k))
        self._impl = _core.global_space(manifold._impl, k)

    @property
    def complex(self) -> Complex:
        """Raises ``TypeError``: numbers live on no complex."""
        raise TypeError("a global space holds numbers and has no cells")

    def dual_space(self) -> FormSpace:
        """The space itself: numbers pair with their covectors by the dot product."""
        return self

    def boundary_space(self) -> FormSpace:
        """Raises ``TypeError``: a global space has no boundary."""
        raise TypeError("a global space holds numbers and has no boundary")

    def form(self, values) -> Form:
        """A form holding ``values`` (a sequence of ``k`` numbers; those given on rank 0 are used)."""
        return Form._from_impl(self, _core.global_space_form(self._impl, [float(v) for v in values]))

    def values(self, form: Form) -> list[float]:
        """The values of ``form`` on every rank (collective)."""
        return list(_core.global_space_values(self._impl, form._impl))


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
                            order: int = 4, kind: FieldKind = FieldKind.COMPONENTS, scheme=None) -> None:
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

        With ``scheme`` (a :class:`~declib.operators.HodgeScheme` or
        :class:`~declib.operators.HodgeOptions`) the data are reduced as the
        Hodge stars of that scheme read them: the de Rham map for every scheme
        but two. The collocation star also reads the cells beyond two or more
        walls (the edges and corners of the box), which this fills and the
        plain form derives from the faces (rate 2.2 to 2.5 there at order 6);
        the SBP variant of the high-order star reads norm-weighted values (see
        :func:`~declib.operators.star_reduction`).

        Mirror of :cpp:func:`declib::Form::set_boundary_values`.
        """
        if isinstance(region, Form):
            self._impl.set_boundary_values_from(region._impl)
            return
        if omega is None:
            raise TypeError("set_boundary_values needs a region and a function, or a boundary form")
        if scheme is not None:
            from .operators import _hodge
            self._impl.set_boundary_values_scheme(region._impl, omega, order, kind.value, _hodge(scheme))
            return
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

    @property
    def has_data(self) -> bool:
        """Whether the form carries natural boundary data or exterior values.

        Mirror of :cpp:func:`declib::Form::has_data`.
        """
        return self._impl.has_data()

    def clear_data(self) -> None:
        """Drop the natural boundary data and the exterior values (the owned values stay)."""
        self._impl.clear_data()

    def add_data(self, a: float, x: Form) -> Form:
        """Add ``a`` times the data (natural boundary data and exterior values) of ``x`` to those of this form.

        The owned values do not change. Tangents and covectors carry data
        beside their values; this is their sum. Mirror of
        :cpp:func:`declib::Form::add_data`.
        """
        self._impl.add_data(a, x._impl)
        return self

    def scale_data(self, a: float) -> Form:
        """Scale the data of this form by ``a``. Mirror of :cpp:func:`declib::Form::scale_data`."""
        self._impl.scale_data(a)
        return self

    def data_dot(self, w: Form) -> float:
        """The Euclidean product of the data parts of this form and ``w``, each cell outside the domain once.

        ``dot(x, y) + x.data_dot(y)`` is the product of the full vectors that
        adjoint dot tests use. Mirror of :cpp:func:`declib::Form::data_dot`.
        """
        return self._impl.data_dot(w._impl)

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


class MultiFormSpace:
    """The product :math:`V_0 \\times V_1 \\times \\dots` of form spaces on one manifold.

    Mirror of :cpp:class:`declib::MultiFormSpace`: the space of the unknowns
    of a mixed problem. Its forms (:class:`MultiForm`) store all components
    in one monolithic vector, in ``DMComposite`` ordering: on each rank the
    owned values of component 0, then those of component 1, and so on. The
    components are views into it.

    A multi-form space is a sequence of its component spaces: ``len(W)``,
    ``W[i]``, ``W["name"]`` and iteration work.

    Parameters
    ----------
    spaces : list of FormSpace
        The component spaces, in order; all on the same manifold.
    names : list of str, optional
        One unique name per component; the default is ``"0"``, ``"1"``, ...
    """

    def __init__(self, spaces: list[FormSpace], names: list[str] | None = None):
        self.components = tuple(spaces)
        """The component spaces."""
        self._impl = _core.MultiFormSpace([s._impl for s in self.components], list(names or []))

    @classmethod
    def _from_impl(cls, components, impl) -> MultiFormSpace:
        out = cls.__new__(cls)
        out.components = tuple(components)
        out._impl = impl
        return out

    def __len__(self) -> int:
        return len(self.components)

    def __iter__(self):
        return iter(self.components)

    def __getitem__(self, i: int | str) -> FormSpace:
        return self.components[self.index(i) if isinstance(i, str) else i]

    @property
    def names(self) -> tuple[str, ...]:
        """The component names."""
        return tuple(self._impl.name(i) for i in range(len(self)))

    def index(self, name: str) -> int:
        """Index of the component called ``name``; raises ``TypeError`` for an unknown name."""
        return self._impl.index(name)

    @property
    def manifold(self) -> DiscreteManifold:
        """The manifold shared by all components."""
        return self.components[0].manifold

    @property
    def global_size(self) -> int:
        """Number of values over all ranks and components."""
        return self._impl.global_size()

    @property
    def local_size(self) -> int:
        """Number of values owned by this rank, over all components."""
        return self._impl.local_size()

    def global_is(self, i: int | str):
        """Monolithic global indices of component ``i`` owned by this rank, as a ``petsc4py.PETSc.IS``.

        For ``PCFIELDSPLIT`` and ``Vec.getSubVector``. See
        :cpp:func:`declib::MultiFormSpace::global_is`.
        """
        return self._impl.global_is(self.index(i) if isinstance(i, str) else i)

    def essential_is(self):
        """Monolithic indices of the values constrained by the components' essential conditions (owned by this rank)."""
        return self._impl.essential_is()

    def monolithic_index(self, i: int, g: int) -> int:
        """The monolithic index of global index ``g`` of component ``i``."""
        return self._impl.monolithic_index(i, g)

    def same_type_as(self, other: MultiFormSpace) -> bool:
        """Same number of components, each of the same type."""
        return len(self) == len(other) and all(a.same_type_as(b) for a, b in zip(self, other))

    def dual_space(self) -> MultiFormSpace:
        """The product of the components' dual spaces, with the same names."""
        return MultiFormSpace._from_impl([s.dual_space() for s in self], self._impl.dual_space())

    def zeros(self) -> MultiForm:
        """A new multi-form with all values zero."""
        return MultiForm(self)

    def view_of(self, vec) -> MultiForm:
        """A multi-form that uses the monolithic ``petsc4py.PETSc.Vec`` ``vec`` as its values, without copying."""
        return MultiForm._wrap(self, vec)


class MultiForm:
    """An element of a :class:`MultiFormSpace`: one form per component.

    Mirror of :cpp:class:`declib::MultiForm`. ``x[i]`` and ``x["name"]``
    are :class:`Form` views into the monolithic vector :attr:`vec`, so
    writes through either are seen by the other. Assigning a form to a
    component, ``x[i] = f``, copies the values (and boundary data) of ``f``
    into it.

    Parameters
    ----------
    space : MultiFormSpace
        Space of the new (zero) multi-form.
    """

    def __init__(self, space: MultiFormSpace):
        self.space = space
        self._impl = space._impl.create_multi_form()
        self._components = None

    @classmethod
    def _wrap(cls, space: MultiFormSpace, vec) -> MultiForm:
        out = cls.__new__(cls)
        out.space = space
        out._impl = space._impl.view_of(vec)
        out._components = None
        out._vec_ref = vec
        return out

    @classmethod
    def _from_impl(cls, space: MultiFormSpace, impl) -> MultiForm:
        out = cls.__new__(cls)
        out.space = space
        out._impl = impl
        out._components = None
        return out

    def _views(self) -> list[Form]:
        if self._components is None:
            self._components = [Form._from_impl(s, self._impl.component(i)) for i, s in enumerate(self.space)]
        return self._components

    def __len__(self) -> int:
        return len(self.space)

    def __iter__(self):
        return iter(self._views())

    def _index(self, i: int | str) -> int:
        return self.space.index(i) if isinstance(i, str) else i

    def __getitem__(self, i: int | str) -> Form:
        return self._views()[self._index(i)]

    def __setitem__(self, i: int | str, f: Form) -> None:
        self._impl.set_component(self._index(i), f._impl)

    @property
    def vec(self):
        """The monolithic vector as a ``petsc4py.PETSc.Vec`` (shared, not copied)."""
        return self._impl.global_vec()

    def to_numpy(self):
        """Host copy of the owned values, in monolithic ordering."""
        return self.vec.getArray(readonly=True).copy()

    def copy(self) -> MultiForm:
        """A deep copy in the same space, boundary data of the components included."""
        return MultiForm._from_impl(self.space, self._impl.copy())

    def copy_from(self, x: MultiForm) -> None:
        """Copy the values of ``x`` (same space type) into this multi-form."""
        self._impl.copy_from(x._impl)

    def axpy(self, a: float, x: MultiForm) -> MultiForm:
        """``self += a * x``."""
        self._impl.axpy(a, x._impl)
        return self

    def scale(self, a: float) -> MultiForm:
        """``self *= a``."""
        self._impl.scale(a)
        return self

    def fill(self, a: float) -> MultiForm:
        """Set every value of every component to ``a``."""
        self._impl.fill(a)
        return self

    def dot(self, x: MultiForm) -> float:
        """The Euclidean dot product of the monolithic vectors."""
        return self._impl.dot(x._impl)

    def norm(self, kind: str = "2") -> float:
        """Euclidean (``"2"``) or max (``"max"``) norm of the monolithic vector."""
        return self._impl.norm2() if kind == "2" else self._impl.norm_max()

    def __iadd__(self, other: MultiForm) -> MultiForm:
        return self.axpy(1.0, other)

    def __isub__(self, other: MultiForm) -> MultiForm:
        return self.axpy(-1.0, other)

    def __imul__(self, a: float) -> MultiForm:
        return self.scale(a)
