"""Linear, bilinear and nonlinear operators on discrete forms."""

from __future__ import annotations

import builtins
import dataclasses
import enum
import math
from collections.abc import Callable

from declib import _core
from declib.core import Complex, Orientation
from declib.forms import BoundaryRegion, Bundle, FieldKind, Form, FormSpace, MultiForm, MultiFormSpace
from declib.material import CoefficientAverage, Material, MaterialSeries


class LinearOperator:
    """A linear map :math:`A : V \\to W` between form spaces or multi-form spaces.

    Mirror of :cpp:class:`declib::LinearOperator`. Call an operator to apply
    it and compose operators with ``@``. An operator on forms also acts on
    one-component :class:`~declib.forms.MultiForm` objects, and a
    :class:`MultiOperator` is the block kind of linear operator: the two mix
    in sums and products (the result is a :class:`MultiOperator`), and
    problems take either. Python subclasses may override :meth:`apply` to
    prototype an operator on the host before writing a kernel.
    """

    domain: FormSpace
    """Space of inputs (``None`` for a block operator with several components)."""
    range: FormSpace
    """Space of outputs (``None`` for a block operator with several components)."""

    @property
    def domains(self) -> MultiFormSpace:
        """The domain as a multi-form space, with one component for an operator on forms."""
        d = self.__dict__.get("_domains_cache")
        if d is None:
            d = self.__dict__["_domains_cache"] = MultiFormSpace([self.domain])
        return d

    @property
    def ranges(self) -> MultiFormSpace:
        """The range as a multi-form space, with one component for an operator on forms."""
        r = self.__dict__.get("_ranges_cache")
        if r is None:
            r = self.__dict__["_ranges_cache"] = MultiFormSpace([self.range])
        return r

    @property
    def rows(self) -> int:
        """Number of block rows (components of the range), 1 for an operator on forms."""
        return len(self.ranges)

    @property
    def cols(self) -> int:
        """Number of block columns (components of the domain), 1 for an operator on forms."""
        return len(self.domains)

    def block(self, i: int, j: int) -> LinearOperator | None:
        """Block :math:`(i, j)`; an operator on forms is its own only block."""
        if (i, j) != (0, 0):
            raise IndexError(f"{self.name}: no block ({i}, {j})")
        return self

    def apply(self, x: Form | MultiForm, y: Form | MultiForm) -> None:
        """Compute :math:`y = A x`, on forms or on one-component multi-forms."""
        if isinstance(x, MultiForm):
            _require_one(self, "apply", x, y)
            self.apply(x[0], y[0])
            return
        self._impl.apply(x._impl, y._impl)

    def __call__(self, x: Form | MultiForm) -> Form | MultiForm:
        """Apply to a form or a multi-form, or build an expression node when ``x`` is an :class:`~declib.composed.Expr`."""
        if isinstance(x, MultiForm):
            y = self.ranges.zeros()
            self.apply(x, y)
            return y
        if not isinstance(x, Form):
            return x._apply_linear(self)
        y = self.range.zeros()
        self.apply(x, y)
        return y

    def apply_transpose(self, y: Form | MultiForm, x: Form | MultiForm) -> None:
        """Algebraic transpose :math:`x = A^T y` of the coefficient matrix."""
        if isinstance(y, MultiForm):
            _require_one(self, "apply_transpose", y, x)
            self.apply_transpose(y[0], x[0])
            return
        self._impl.apply_transpose(y._impl, x._impl)

    @property
    def is_diagonal(self) -> bool:
        """Whether the coefficient matrix is diagonal."""
        return self._impl.is_diagonal()

    @property
    def is_identity(self) -> bool:
        """Whether this operator is the identity on its space.

        See :cpp:func:`declib::LinearOperator::is_identity`.
        """
        return self._impl.is_identity()

    @property
    def reads_boundary_data(self) -> bool:
        """Whether the action reads the natural boundary data of its argument.

        See :cpp:func:`declib::LinearOperator::reads_boundary_data`.
        """
        return self._impl.reads_boundary_data()

    @property
    def reads_exterior_values(self) -> bool:
        """Whether the action reads the exterior values of its argument.

        See :cpp:func:`declib::LinearOperator::reads_exterior_values`.
        """
        return self._impl.reads_exterior_values()

    @property
    def writes_boundary_data(self) -> bool:
        """Whether the action writes natural boundary data into its result.

        See :cpp:func:`declib::LinearOperator::writes_boundary_data`.
        """
        return self._impl.writes_boundary_data()

    @property
    def writes_exterior_values(self) -> bool:
        """Whether the action writes exterior values into its result.

        See :cpp:func:`declib::LinearOperator::writes_exterior_values`.
        """
        return self._impl.writes_exterior_values()

    @property
    def has_data_transpose(self) -> bool:
        """Whether :meth:`apply_transpose` also returns the data part of the result.

        See :cpp:func:`declib::LinearOperator::has_data_transpose`.
        """
        return self._impl.has_data_transpose()

    @property
    def name(self) -> str:
        """Name used in error messages."""
        return self._impl.name()

    def __matmul__(self, other: LinearOperator) -> LinearOperator:
        if isinstance(self, MultiOperator) or isinstance(other, MultiOperator):
            return MultiOperator._of(self) @ MultiOperator._of(other)
        if not other.range.same_type_as(self.domain):
            raise TypeError(f"cannot compose: {other.range.type} does not match {self.domain.type}")
        return _Wrapped(other.domain, self.range, _core.compose(self._impl, other._impl))

    def __add__(self, other: LinearOperator) -> LinearOperator:
        if isinstance(self, MultiOperator) or isinstance(other, MultiOperator):
            return MultiOperator._of(self) + MultiOperator._of(other)
        _check_same_spaces(self, other)
        return _Wrapped(self.domain, self.range, _core.add(self._impl, other._impl))

    def __sub__(self, other: LinearOperator) -> LinearOperator:
        if isinstance(self, MultiOperator) or isinstance(other, MultiOperator):
            return MultiOperator._of(self) - MultiOperator._of(other)
        _check_same_spaces(self, other)
        return _Wrapped(self.domain, self.range, _core.subtract(self._impl, other._impl))

    def __rmul__(self, a: float) -> LinearOperator:
        return _Wrapped(self.domain, self.range, _core.scale(a, self._impl))

    def __neg__(self) -> LinearOperator:
        return (-1.0) * self

    @property
    def T(self) -> LinearOperator:
        """The algebraic transpose :math:`A^T : W \\to V` as an operator."""
        return _Wrapped(self.range, self.domain, _core.transpose(self._impl))

    def pairing_adjoint(self) -> LinearOperator:
        """The adjoint :math:`A^\\dagger` under the duality pairing.

        Maps ``range.dual_space()`` to ``domain.dual_space()`` with
        :math:`\\langle A x, \\beta \\rangle = \\langle x, A^\\dagger \\beta \\rangle`.
        """
        return _Wrapped(self.range.dual_space(), self.domain.dual_space(),
                        self._impl.pairing_adjoint())

    def shell(self):
        """A matrix-free ``petsc4py.PETSc.Mat``."""
        return self._impl.shell()

    def assemble(self, mat_type: str = "aijkokkos"):
        """An assembled ``petsc4py.PETSc.Mat`` of the given type."""
        return self._impl.assemble(mat_type)

    def assemble_transpose(self, mat_type: str = "aijkokkos"):
        """The assembled transpose :math:`A^T` as a ``petsc4py.PETSc.Mat``.

        See :cpp:func:`declib::LinearOperator::assemble_transpose`.
        """
        return self._impl.assemble_transpose(mat_type)

    def assemble_into(self, mat) -> None:
        """Refill ``mat``, returned earlier by :meth:`assemble`, with the current coefficients.

        The matrix object stays the same, so a ``KSP`` or ``SNES`` holding it
        sees the new values. Products keep their symbolic phase between
        refills while the factors' sparsity patterns stay the same. See
        :cpp:func:`declib::LinearOperator::assemble_into`.
        """
        self._impl.assemble_into(mat)

    @property
    def symbolic_products(self) -> int:
        """Symbolic matrix-product phases run by :meth:`assemble_into` (for tests and diagnostics).

        See :cpp:func:`declib::LinearOperator::symbolic_products`.
        """
        return self._impl.symbolic_products()


def _impl_of(A: LinearOperator):
    """The core operator of ``A``; a Python subclass that only overrides :meth:`~LinearOperator.apply` is wrapped."""
    impl = getattr(A, "_impl", None)
    return impl if impl is not None else _core.python_operator(A)


def _require_one(op: LinearOperator, what: str, *args: MultiForm) -> None:
    if op.rows != 1 or op.cols != 1:
        raise TypeError(f"LinearOperator.{what}: {op.name} acts on multi-forms of {op.cols} components; pass multi-forms")
    if any(len(a) != 1 for a in args):
        raise TypeError(f"LinearOperator.{what}: {op.name} acts on one-component multi-forms")


def _check_same_spaces(a: LinearOperator, b: LinearOperator) -> None:
    if not (a.domain.same_type_as(b.domain) and a.range.same_type_as(b.range)):
        raise TypeError("cannot add operators with different domains or ranges")


class _Wrapped(LinearOperator):
    def __init__(self, domain: FormSpace, range: FormSpace, impl):
        self.domain, self.range, self._impl = domain, range, impl


def inverse(A: LinearOperator, rtol: float = 1e-10, prefix: str = "") -> LinearOperator:
    """:math:`A^{-1}`: exact for diagonal operators, otherwise a ``KSP`` solve.

    See :cpp:func:`declib::inverse`.
    """
    if isinstance(A, MultiOperator):
        if A.rows != 1 or A.cols != 1:
            raise TypeError(f"inverse: {A.name} is a block operator; solve with a LinearSolver")
        A = A.as_operator()
    return _Wrapped(A.range, A.domain, _core.inverse(A._impl, rtol, prefix))


def identity(space: FormSpace | MultiFormSpace) -> LinearOperator | MultiOperator:
    """The identity on ``space``: a :class:`MultiOperator` for a :class:`~declib.forms.MultiFormSpace`."""
    if isinstance(space, MultiFormSpace):
        return MultiOperator._from_impl(space, space, _core.multi_identity(space._impl))
    return _Wrapped(space, space, _core.identity(space._impl))


def layout_identity(source: FormSpace, target: FormSpace) -> LinearOperator:
    """The identity of coefficients from ``source`` to ``target``, two spaces with the same layout.

    Identifies, for example, the dual faces and the primal edges of a staggered grid
    (straight-on-primal): :math:`y_i = x_i`. Its transpose is ``layout_identity(target, source)``.
    Raises ``TypeError`` when the layouts differ. See :cpp:func:`declib::layout_identity`.
    """
    return _Wrapped(source, target, _core.layout_identity(source._impl, target._impl))


def fiber_map(source: FormSpace, target: FormSpace, matrix: list) -> LinearOperator:
    """The same linear map of fiber values on every cell, :math:`y_{c,r} = \\sum_k M_{rk} x_{c,k}`.

    ``matrix`` is :math:`M`, rank(``target``) rows of rank(``source``) entries (a nested list, or a
    flat one row by row), for two spaces with the same cells: the sum of the components of a
    vector-valued density is ``fiber_map(vectors, scalars, [[1, 1]])`` in 2D, and its transpose copies a
    scalar to every component. Its transpose is the map of :math:`M^T`. Raises ``TypeError`` for a
    matrix of the wrong size or spaces with different cells. See :cpp:func:`declib::fiber_map`.
    """
    flat = [float(v) for row in matrix for v in (row if hasattr(row, "__iter__") else [row])]
    return _Wrapped(source, target, _core.fiber_map(source._impl, target._impl, flat))


def diagonal(d: Form) -> LinearOperator:
    """The diagonal operator :math:`y_i = d_i x_i` on the space of ``d``.

    Holds a copy of ``d``. Its own transpose, diagonal, and assembled as a
    diagonal matrix; :func:`inverse` of it is exact. See :cpp:func:`declib::diagonal`.
    """
    return _Wrapped(d.space, d.space, _core.diagonal(d._impl))


class ExteriorDerivative(LinearOperator):
    """Exterior derivative :math:`d : \\Lambda^k \\to \\Lambda^{k+1}`.

    Mirror of :cpp:class:`declib::ExteriorDerivative`. Metric-free;
    :math:`d \\circ d = 0` to round-off. Scalar and trivial bundles only;
    use :class:`CovariantExteriorDerivative` for tangent and cotangent
    bundles.

    Parameters
    ----------
    domain : FormSpace
        Space of :math:`k`-forms, :math:`k < n`.
    """

    def __init__(self, domain: FormSpace):
        t = domain.type
        self.domain = domain
        self.range = domain.manifold.space(t.degree + 1, t.orientation, t.bundle)
        self._impl = _core.ExteriorDerivative(domain._impl)


class CovariantExteriorDerivative(LinearOperator):
    """Covariant exterior derivative :math:`d^\\nabla` of bundle-valued forms.

    Mirror of :cpp:class:`declib::CovariantExteriorDerivative`. Uses the
    connection of the manifold for the form's bundle
    (:meth:`declib.manifold.DiscreteManifold.connection`). With the trivial
    connection of the global Cartesian frame it is :math:`d` applied to
    each fiber component, on any geometry, and
    :math:`d^\\nabla \\circ d^\\nabla = 0` to round-off.

    Parameters
    ----------
    domain : FormSpace
        Space of bundle-valued :math:`k`-forms, :math:`k < n`.
    """

    def __init__(self, domain: FormSpace):
        t = domain.type
        self.domain = domain
        self.range = domain.manifold.space(t.degree + 1, t.orientation, t.bundle)
        self._impl = _core.CovariantExteriorDerivative(domain._impl)


class HodgeScheme(enum.Enum):
    """Discretization of the Hodge star. Mirror of :cpp:enum:`declib::HodgeScheme`."""

    DIAGONAL = "diagonal"
    """Ratio of dual to primal measures; needs an orthogonal geometry."""
    GALERKIN = "galerkin"
    """Mass matrix of tensor-product Whitney forms (order 2) or mimetic Galerkin difference forms
    (orders 4 and 6, :meth:`HodgeOptions.mgd`) on any rectilinear or structured mapped geometry,
    orthogonal or not; one direction of each pair is the sparse matrix and the other its inverse, a
    Krylov solve (see :class:`HodgeOptions`)."""
    DISCRETE_GEOMETRIC = "discrete_geometric"
    """Discrete geometric star of Codecasa, Specogna and Trevisan, with piecewise-uniform basis functions
    built from edge, face and dual vectors on any rectilinear or structured mapped geometry; symmetric
    positive definite up to the pairing signs and exact for uniform fields (see :class:`HodgeOptions`)."""
    METRIC_AVERAGED = "metric_averaged"
    """Metric-averaged star after Toy and Nair, a point stencil from the compound inverse metric with
    four-point averaged cross terms on any rectilinear or structured mapped geometry; the diagonal star
    on orthogonal grids, symmetric up to the pairing signs, and positive definite while the grid is not
    too skewed (checked when the star is built; see :class:`HodgeOptions`)."""
    HIGH_ORDER = "high_order"
    """Order 4 or 6 stars on rectilinear geometries (the SBP variant also on orthogonal maps), symmetrically
    truncated at the walls of uniform layouts and closed by symmetric blocks on the shifted layouts; see
    :class:`HodgeOptions`."""
    COLLOCATION = "collocation"
    """Collocation star of order 4 or 6 on rectilinear and structured mapped geometries, orthogonal or
    not (:meth:`HodgeOptions.collocation`): the summation-by-parts norms with the metric read at the
    staggered points of the cells (cross terms through midpoint interpolations), and a metric-free
    pairing of deconvolutions that turns its mass matrix into a star between cell integrals on both
    complexes. The high-order form of :attr:`METRIC_AVERAGED`; on rectilinear grids and orthogonal maps
    its mass matrix with the averaged metric stencil is the star of :attr:`HighOrderVariant.SBP`. Non-periodic axes need the
    ``uniform_primal`` or ``uniform_dual`` layout and at least 10 cells (order 4), 14 or 19 (order 6);
    the forward star writes the natural data of its result there, also on the edges and corners of the
    box (wall rows of order 2 and 3). See :class:`CollocationVariant` and :class:`MetricStencil`."""


class HighOrderVariant(enum.Enum):
    """Target of the high-order Hodge star. Mirror of :cpp:enum:`declib::HighOrderVariant`."""

    PAM = "pam"
    """Deconvolve along the source cell's axes only, giving the point value at the target cell's centre times its measure."""
    FULL = "full"
    """Also convolve along the target cell's axes, giving the integral over the target cell to the order."""
    SBP = "sbp"
    """The norm weights of staggered summation-by-parts operators (interior order 4 or 6, wall order 2
    or 3): an edge factor on the axes the primal source cell spans and a diagonal vertex factor on the
    others, as a tensor product. Sparse from the primal complex only; non-periodic axes need the
    ``uniform_primal`` or ``uniform_dual`` layout, at least 10 cells (order 4), 14 or 18 (order 6,
    ``uniform_primal`` or ``uniform_dual``), and a topology stencil width of 3, 5 or 7. Its dual cochains
    are norm-weighted values, not dual cell integrals. On orthogonal maps the Lame coefficients go into the
    norms (symmetric positive definite on any such map); PAM and FULL need a rectilinear geometry. See
    :cpp:enumerator:`declib::HighOrderVariant::Sbp`."""


class GalerkinVariant(enum.Enum):
    """Which Galerkin star of a basis. Mirror of :cpp:enum:`declib::GalerkinVariant`."""

    MASS = "mass"
    """The mass matrix of the basis of the source complex."""
    CROSS_PAIRED = "cross_paired"
    """The cross-paired star (one MGD basis per complex, joined by the metric-free cross pairing
    :meth:`HodgeStar.cross_pairing`): a solve in each direction, symmetric in :class:`CrossPairing`,
    cell integrals on both complexes."""


class CollocationVariant(enum.Enum):
    """Which collocation star. Mirror of :cpp:enum:`declib::CollocationVariant`."""

    CROSS_PAIRED = "cross_paired"
    """The star between cell integrals, :math:`P^{-T} D M` from primal-hosted forms (the point
    values, then one fixed-polynomial pairing solve per axis the dual cells span) and :math:`\\pm M^{-1} D P^T` from
    dual-hosted ones (the pairing, then a Krylov solve). Symmetric in :class:`CrossPairing`; not
    assemblable (use :meth:`HodgeStar.mass` and :meth:`HodgeStar.cross_pairing`). With the metric on
    the dual side (:attr:`HodgeOptions.sparse_from`) the roles swap: explicit from dual-hosted forms,
    a Krylov solve with the dual mass matrix from primal-hosted ones."""
    MASS = "mass"
    """The mass star :math:`D M` (sparse, symmetric positive definite up to the pairing signs) and its
    inverse, a Krylov solve (sparse from the dual complex with the metric on the dual side). Its dual-hosted values are pairing-weighted, :math:`P^T` times the dual
    cell integrals, to the order. On rectilinear grids and orthogonal maps, with
    :attr:`MetricStencil.AVERAGED`, it is the star of :attr:`HighOrderVariant.SBP`."""


class MetricStencil(enum.Enum):
    """How the collocation star reads the off-diagonal metric terms. Mirror of
    :cpp:enum:`declib::MetricStencil`."""

    AVERAGED = "averaged"
    """Each cross term is the mean of the two orderings of "multiply by the metric at a point" and
    "interpolate to the other component's points". Diagonal on rectilinear grids and orthogonal maps;
    on other maps positive definite while the grid is not too skewed, which is checked when the star
    is built (``TypeError`` otherwise)."""
    COLLOCATED = "collocated"
    """All components are interpolated to the points of each component and the full metric applied
    there, averaged over the components: positive definite on every valid map, with no check. It also
    interpolates the diagonal blocks and damps the highest grid modes."""
    SPLIT = "split"
    """The metric split into a diagonal part, applied at each component's own points, and a positive
    semidefinite rest, applied as in :attr:`COLLOCATED`: positive definite on every valid map, with less
    damping than :attr:`COLLOCATED`."""


@dataclasses.dataclass
class HodgeOptions:
    """Discretization of a Hodge star. Mirror of :cpp:struct:`declib::HodgeOptions`.

    Every function that takes a ``scheme`` accepts either a
    :class:`HodgeScheme` or a :class:`HodgeOptions`.
    """

    scheme: HodgeScheme = HodgeScheme.DIAGONAL
    """The discretization."""
    order: int = 0
    """2, 4 or 6 for :attr:`HodgeScheme.HIGH_ORDER` (2 is the diagonal star) and
    :attr:`HodgeScheme.GALERKIN` (2 is the Whitney basis, 4 and 6 the mimetic Galerkin difference
    bases of degree 3 and 5), 4 or 6 for :attr:`HodgeScheme.COLLOCATION`; 0 picks the scheme's
    default: 4 for the high-order and collocation stars, 2 for the Galerkin star."""
    variant: HighOrderVariant = HighOrderVariant.PAM
    """The target of the high-order star."""
    galerkin_variant: GalerkinVariant = GalerkinVariant.MASS
    """The Galerkin star of the basis."""
    collocation_variant: CollocationVariant = CollocationVariant.CROSS_PAIRED
    """The collocation star, between cell integrals or the mass star."""
    metric_stencil: MetricStencil = MetricStencil.AVERAGED
    """How the collocation star reads the off-diagonal metric terms."""
    sparse_from: tuple = (None, None, None, None)
    """Per primal cell dimension :math:`k_s = 0, \\dots, 3`: the :class:`~declib.core.Complex` whose
    cells are the source of the sparse stencil star of that primal-dual pair (the other direction is
    its inverse, a Krylov solve), or ``None`` for the default: for :attr:`HodgeScheme.HIGH_ORDER` the
    direction whose source cells span more axes, primal to dual on a tie; for
    :attr:`HodgeScheme.GALERKIN`, :attr:`HodgeScheme.DISCRETE_GEOMETRIC`,
    :attr:`HodgeScheme.METRIC_AVERAGED`, :attr:`HodgeScheme.COLLOCATION` and
    :attr:`HighOrderVariant.SBP` primal to dual for every pair (the SBP variant accepts no other
    choice; :attr:`HodgeScheme.COLLOCATION` with ``Complex.DUAL`` puts the metric on the dual side of
    the pair, so that the star from dual forms is explicit, with every metric stencil and material)."""
    quadrature_points: int = 0
    """Gauss points per axis on each piece of a source cell for :attr:`HodgeScheme.GALERKIN`, and on
    each curved segment and face for :attr:`HodgeScheme.DISCRETE_GEOMETRIC`; 0 picks
    the default (for the Galerkin star of degree :math:`p`, order :math:`p + 1`: :math:`p + 1` on
    rectilinear geometries, :math:`p + 1 + r` for coordinates of degree :math:`r`, :math:`p + 4` for
    analytic maps; for the discrete geometric star 2, :math:`r + 2` and 5). Ignored by
    :attr:`HodgeScheme.METRIC_AVERAGED`."""
    matrix_free: bool = False
    """:attr:`HodgeScheme.GALERKIN` only: apply the mass matrix without assembling it, by a Kokkos
    kernel that integrates each cell by sum factorization from metric and material factors stored at
    the quadrature points. The sparse direction applies it, the inverse direction runs CG on it with
    Jacobi from its diagonal (unless the exact tensor-product solve applies); ``assemble`` still
    assembles. Off by default: it skips the assembly, which dominates the build at orders 4 and 6,
    but costs several times the arithmetic of a sparse product per application on CPUs. The
    topology's ghost layers must cover the basis functions of each rank's cells (a stencil width of
    the order plus one is enough; ``TypeError`` otherwise). Mirror of
    :cpp:member:`declib::HodgeOptions::matrix_free`."""
    inverse_rtol: float = 1e-12
    """Relative tolerance of the Krylov solve of the inverse direction of a non-diagonal pair (and of
    the solves with the cross pairing of :attr:`GalerkinVariant.CROSS_PAIRED`; the pairing solves of
    :attr:`CollocationVariant.CROSS_PAIRED` are a fixed polynomial and do not read it)."""
    inverse_prefix: str = ""
    """PETSc options prefix of that solve."""

    @classmethod
    def high_order(cls, order: int = 4, variant: HighOrderVariant = HighOrderVariant.PAM) -> HodgeOptions:
        """The high-order star of ``order`` and ``variant``."""
        return cls(HodgeScheme.HIGH_ORDER, order, variant)

    @classmethod
    def galerkin(cls, quadrature_points: int = 0, order: int = 2,
                 variant: GalerkinVariant = GalerkinVariant.MASS) -> HodgeOptions:
        """The Galerkin star of ``order`` (2: Whitney, 4 and 6: MGD) and ``variant``, with
        ``quadrature_points`` Gauss points per axis (0: the default)."""
        return cls(HodgeScheme.GALERKIN, order=order, galerkin_variant=variant,
                   quadrature_points=quadrature_points)

    @classmethod
    def mgd(cls, order: int = 4, variant: GalerkinVariant = GalerkinVariant.MASS) -> HodgeOptions:
        """The Galerkin star of the mimetic Galerkin difference basis of ``order`` (4 or 6)."""
        return cls.galerkin(0, order, variant)

    @classmethod
    def discrete_geometric(cls, quadrature_points: int = 0) -> HodgeOptions:
        """The discrete geometric star with ``quadrature_points`` Gauss points (0: the default)."""
        return cls(HodgeScheme.DISCRETE_GEOMETRIC, quadrature_points=quadrature_points)

    @classmethod
    def metric_averaged(cls) -> HodgeOptions:
        """The metric-averaged star."""
        return cls(HodgeScheme.METRIC_AVERAGED)

    @classmethod
    def collocation(cls, order: int = 4, variant: CollocationVariant = CollocationVariant.CROSS_PAIRED,
                    stencil: MetricStencil = MetricStencil.AVERAGED) -> HodgeOptions:
        """The collocation star of ``order`` (4 or 6), ``variant`` and metric ``stencil``."""
        return cls(HodgeScheme.COLLOCATION, order=order, collocation_variant=variant, metric_stencil=stencil)

    def _to_core(self) -> dict:
        def complex_name(c):
            if c is None:
                return None
            return c.value if isinstance(c, Complex) else str(c)

        sparse = [complex_name(c) for c in self.sparse_from]
        return {"scheme": self.scheme.value, "order": int(self.order), "variant": self.variant.value,
                "galerkin_variant": self.galerkin_variant.value,
                "collocation_variant": self.collocation_variant.value,
                "metric_stencil": self.metric_stencil.value,
                "sparse_from": sparse, "quadrature_points": int(self.quadrature_points),
                "matrix_free": bool(self.matrix_free),
                "inverse_rtol": float(self.inverse_rtol), "inverse_prefix": str(self.inverse_prefix)}


def _hodge(scheme) -> dict:
    """The core options dict of a :class:`HodgeScheme` or :class:`HodgeOptions`."""
    if isinstance(scheme, HodgeScheme):
        scheme = HodgeOptions(scheme)
    return scheme._to_core()


class HodgeStar(LinearOperator):
    """Hodge star :math:`\\star : \\Lambda^k \\to \\tilde\\Lambda^{n-k}`.

    Mirror of :cpp:class:`declib::HodgeStar`. Flips the orientation.

    Parameters
    ----------
    domain : FormSpace
        Space of :math:`k`-forms of either orientation.
    scheme : HodgeScheme or HodgeOptions, default HodgeScheme.DIAGONAL
        Discretization. With :meth:`HodgeOptions.high_order`,
        :meth:`HodgeOptions.galerkin`, :meth:`HodgeOptions.discrete_geometric`,
        :meth:`HodgeOptions.metric_averaged` or :meth:`HodgeOptions.collocation`, the direction of each
        primal-dual pair that is not the sparse stencil or matrix is its exact inverse (a
        Krylov solve, not assemblable); the cross-paired stars solve in both directions.
    material : declib.material.Material, optional
        Material coefficient :math:`w`: the star becomes
        :math:`\\star_w = w \\star`, with one diamond average of :math:`w`
        per primal–dual pair for the diagonal star (see
        :class:`~declib.material.Material`), and :math:`w` inside the mass
        matrix for the Galerkin and discrete geometric stars (inside the metric coefficients for the
        metric-averaged star).
    """

    def __init__(self, domain: FormSpace, scheme: HodgeScheme | HodgeOptions = HodgeScheme.DIAGONAL,
                 material: Material | None = None):
        t = domain.type
        n = domain.manifold.dimension
        self.domain = domain
        self.range = domain.manifold.space(n - t.degree, t.orientation.opposite(), t.bundle)
        self.scheme = scheme
        self.material = material
        self._impl = _core.HodgeStar(domain._impl, _hodge(scheme), material._impl if material else None)

    @property
    def is_sparse(self) -> bool:
        """Whether this star is applied directly (a stencil or sparse matrix), not by a solve.

        Mirror of :cpp:func:`declib::HodgeStar::is_sparse`.
        """
        return _core.hodge_star_is_sparse(self._impl)

    def mass(self) -> LinearOperator:
        """The sparse star :math:`D M` of this pair. Mirror of :cpp:func:`declib::HodgeStar::mass`.

        For the Galerkin, discrete geometric, metric-averaged and collocation schemes: the sparse direction of
        the pair (this star, or the star of the range with the reciprocal material when this one is
        the inverse, a solve), assemblable, for block formulations and energies. Raises
        ``TypeError`` for the other schemes.
        """
        impl, forward = _core.hodge_star_mass(self._impl)
        if forward:
            return _Wrapped(self.domain, self.range, impl)
        return _Wrapped(self.range, self.domain, impl)

    def mass_approximate_inverse(self, essential: list[BoundaryRegion] | None = None) -> LinearOperator | None:
        """A symmetric positive definite approximate inverse of the matrix :math:`M` of :meth:`mass`, or ``None``.

        Mirror of :cpp:func:`declib::HodgeStar::mass_approximate_inverse`, for
        :meth:`declib.solvers.LinearProblem.set_approximate_inverse`: for the Galerkin scheme, the
        exact tensor-product inverse of the mass matrix of the reference grid, scaled to the
        diagonal of :math:`M`, from the range of :meth:`mass` to its domain (without the signs
        :math:`D`). With ``essential`` faces, for
        :math:`P M P + I - P`, where :math:`P` zeroes the values in those faces. ``None`` for the
        other schemes. Raises ``TypeError`` for ``essential`` faces of a pair that is sparse from the
        dual complex.
        """
        impl, forward = _core.hodge_star_mass_approximate_inverse(self._impl, [r._impl for r in essential or []])
        if impl is None:
            return None
        # From the range of mass() to its domain.
        return _Wrapped(self.range, self.domain, impl) if forward else _Wrapped(self.domain, self.range, impl)

    def cross_pairing(self) -> LinearOperator:
        """The cross pairing :math:`P_{ij} = \\int \\tilde W_i \\wedge W_j` of a cross-paired star.

        Mirror of :cpp:func:`declib::HodgeStar::cross_pairing`: from the primal-hosted space of the
        pair to the dual-hosted one, metric free and assemblable. For the collocation star it is the
        tensor product of the 1D deconvolutions along every axis. Raises ``TypeError`` unless the
        star is :attr:`GalerkinVariant.CROSS_PAIRED` or :attr:`CollocationVariant.CROSS_PAIRED`.
        """
        impl = _core.hodge_star_cross_pairing(self._impl)
        primal = self.domain.complex is Complex.PRIMAL
        p, d = (self.domain, self.range) if primal else (self.range, self.domain)
        return _Wrapped(p, d, impl)


class MaterialHodgeStar:
    r"""The diagonal Hodge star with its material coefficient as an input: :math:`(c, x) \mapsto \star_{w(c)} x`.

    Mirror of :cpp:class:`declib::MaterialHodgeStar`, so that materials (permittivity, permeability,
    conductivity, diffusivity) are differentiable inputs of expression graphs. The coefficient :math:`c` is a
    0-form of ``coefficient`` on the mesh of the star, read as :meth:`Material.from_form
    <declib.material.Material.from_form>` reads it: hosted on the dual complex it is piecewise constant per
    primal :math:`n`-cell, hosted on the primal complex its vertex values are interpolated multilinearly. It is
    scalar, or valued in a trivial bundle of rank :math:`n` for a diagonal tensor. The node is
    :math:`y_\sigma = \bar w_\sigma(c)\, (\star x)_\sigma` with :math:`\bar w_\sigma(c)` the diamond
    average of ``average`` (:math:`1 / \bar w_\sigma` with ``reciprocal``), the star of
    ``Material.from_form(geometry, c, ...)`` applied to :math:`x`.

    Linear in :math:`x`; linear in :math:`c` for the point and arithmetic averages without ``reciprocal``.
    The derivatives in both inputs and the second derivatives of every pair are exact. Rectilinear and
    orthogonal mapped geometries, :attr:`HodgeScheme.DIAGONAL` only. Raises ``TypeError`` for another scheme,
    a coefficient on another mesh or of another type, or a tensor coefficient on cells it does not apply to.

    Parameters
    ----------
    domain : FormSpace
        The space of :math:`x`.
    coefficient : FormSpace
        The space of :math:`c`: a 0-form on the same mesh, scalar or of rank :math:`n`.
    average : declib.material.CoefficientAverage, optional
        Diamond average (``LAYERED`` by default), as for :meth:`Material.from_form <declib.material.Material.from_form>`.
    reading : FieldKind, optional
        Tensor reading, ``ONE_FORM`` (default) or ``N_MINUS_ONE_FORM``.
    order : int, default 4
        Quadrature order on each sub-box of a diamond (vertex-hosted coefficients).
    series : declib.material.MaterialSeries, optional
        Member of each pair the coefficient acts in series along (``LAYERED`` only; ``STRAIGHT`` by
        default).
    scheme : HodgeScheme or HodgeOptions, default HodgeScheme.DIAGONAL
        The star's options.
    reciprocal : bool, default False
        The weights :math:`1 / \bar w` (:meth:`Material.reciprocal <declib.material.Material.reciprocal>`).
    """

    def __init__(self, domain: FormSpace, coefficient: FormSpace,
                 average: CoefficientAverage = CoefficientAverage.LAYERED,
                 reading: FieldKind = FieldKind.ONE_FORM, order: int = 4,
                 series: MaterialSeries = MaterialSeries.STRAIGHT,
                 scheme: HodgeScheme | HodgeOptions = HodgeScheme.DIAGONAL, reciprocal: bool = False,
                 _mass: bool = False):
        t = domain.type
        n = domain.manifold.dimension
        self.domain = domain
        self.coefficient = coefficient
        self.range = domain.dual_space() if _mass else domain.manifold.space(n - t.degree, t.orientation.opposite(),
                                                                              t.bundle)
        self._impl = _core.material_hodge_star(domain._impl, coefficient._impl, average.value, reading.value, order,
                                               series.value, _hodge(scheme), reciprocal, _mass)

    @property
    def inputs(self) -> tuple:
        """The spaces ``(coefficient, domain)`` of the two inputs."""
        return (self.coefficient, self.domain)

    def apply(self, c: Form, x: Form) -> Form:
        r""":math:`\star_{w(c)} x`, a new form of ``range``."""
        y = self.range.zeros()
        self._impl.apply(c._impl, x._impl, y._impl)
        return y

    def weights(self, c: Form) -> Form:
        r"""The pair weights :math:`\bar w_\sigma(c)`: a form of ``range`` with the weight of each pair in every
        component of its cell. Mirror of :cpp:func:`declib::MaterialHodgeStar::weights`."""
        return Form._from_impl(self.range, self._impl.weights(c._impl))

    def is_linear_in(self, s: int) -> bool:
        """Whether the node is linear in input ``s`` (0: the coefficient, 1: the form)."""
        return self._impl.is_linear_in(s)

    def derivative(self, s: int, c: Form, x: Form) -> LinearOperator:
        """The derivative in input ``s`` (0: the coefficient, 1: the form) at ``(c, x)``, a linear operator
        with a matrix-free transpose and an assembled matrix; it follows ``c`` and ``x``."""
        return _Wrapped(self.inputs[s], self.range, self._impl.derivative(s, c._impl, x._impl))

    def apply_second_derivative(self, s: int, t: int, c: Form, x: Form, v: Form, u: Form) -> Form:
        r""":math:`\partial_s \partial_t G(c, x)[v, u]` with ``v`` in input ``s`` and ``u`` in input ``t``."""
        y = self.range.zeros()
        self._impl.apply_second_derivative(s, t, c._impl, x._impl, v._impl, u._impl, y._impl)
        return y

    def apply_second_derivative_transpose(self, s: int, t: int, c: Form, x: Form, v: Form, w: Form) -> Form:
        r""":math:`(\partial_t \partial_s G(c, x)[v])^T w` in input ``t``, ``v`` in input ``s`` and ``w`` in
        ``range``."""
        z = self.inputs[t].zeros()
        self._impl.apply_second_derivative_transpose(s, t, c._impl, x._impl, v._impl, w._impl, z._impl)
        return z

    def __call__(self, c, x):
        r"""The node :math:`\star_{w(c)} x` of expression graphs, for :class:`~declib.composed.Expr` nodes
        ``c`` and ``x``."""
        from declib.composed import Expr

        return Expr._make(self._impl.node(c._impl, x._impl), self.range, (self,) + c._refs + x._refs)

    @property
    def name(self) -> str:
        """The node's name."""
        return self._impl.name()


def material_mass(space: FormSpace, coefficient: FormSpace,
                  average: CoefficientAverage = CoefficientAverage.LAYERED,
                  reading: FieldKind = FieldKind.ONE_FORM, order: int = 4,
                  series: MaterialSeries = MaterialSeries.STRAIGHT,
                  scheme: HodgeScheme | HodgeOptions = HodgeScheme.DIAGONAL,
                  reciprocal: bool = False) -> MaterialHodgeStar:
    r"""The mass :math:`V \to V^*` of ``space`` with its coefficient as an input.

    Mirror of :cpp:func:`declib::material_mass`: for the diagonal scheme the star itself, as
    :class:`MaterialHodgeStar` (same arguments).
    """
    return MaterialHodgeStar(space, coefficient, average, reading, order, series, scheme, reciprocal, _mass=True)


def star_reduction(space: FormSpace, omega: Callable, scheme: HodgeScheme | HodgeOptions,
                   kind: FieldKind = FieldKind.COMPONENTS, order: int = 4) -> Form:
    """The values of a field on ``space`` as the Hodge stars of ``scheme`` read them.

    The star of the de Rham map of the Hodge dual of ``omega`` on the partner
    space (degree :math:`n-k`, opposite orientation, the other complex),
    with the Hodge dual taken in the Cartesian metric (rectilinear
    geometries only). For the SBP variant of the high-order star and a space
    hosted on the dual complex: point values weighted by :math:`S^T H_c`
    along the axes the partner cells span and by the vertex factor
    :math:`H_n h` along the others, the norm-weighted values its dual
    cochains are; this case also runs on orthogonal maps, with the reference
    weights applied to the pull-back of ``omega``. Mirror of
    :cpp:func:`declib::star_reduction`.

    Parameters
    ----------
    space : FormSpace
        Domain space of :math:`k`-forms on either complex.
    omega : callable
        ``omega(*x)`` returns values at the point ``x``, as for
        :meth:`~declib.forms.FormSpace.from_function`.
    scheme : HodgeScheme or HodgeOptions
        The stars of the partner pair.
    kind : FieldKind, optional
        How ``omega`` is read, ``FieldKind.COMPONENTS`` by default.
    order : int, default 4
        Quadrature degree of the de Rham map.
    """
    impl = _core.star_reduction(space._impl, omega, kind.value, _hodge(scheme), order)
    return Form._from_impl(space, impl)


def natural_load(space: FormSpace, region: BoundaryRegion, omega: Callable,
                 scheme: HodgeScheme | HodgeOptions = HodgeScheme.DIAGONAL,
                 kind: FieldKind = FieldKind.COMPONENTS, order: int = 4) -> Form:
    r"""The boundary term :math:`\int_\Gamma W_i \wedge \omega` of a star's basis, for natural data in weak forms.

    A weak or mixed form built from the mass matrices of ``scheme`` takes
    :math:`\mathrm{tr}\star u` or :math:`\mathrm{tr}\star du` as this load, computed on each face of
    ``region`` with the mass matrix of the :class:`BoundaryHodgeStar` of that face alone. Mirror of
    :cpp:func:`declib::natural_load`.

    Parameters
    ----------
    space : FormSpace
        Domain space of :math:`j`-forms hosted on the primal complex, :math:`j \le n-1`.
    region : declib.forms.BoundaryRegion
        The faces: all of them, or one.
    omega : callable
        An :math:`(n-1-j)`-form: ``omega(*x)`` returns values at the point ``x``, as for
        :meth:`~declib.forms.FormSpace.from_function`.
    scheme : HodgeScheme or HodgeOptions, optional
        The star, as :class:`BoundaryHodgeStar` takes it.
    kind : FieldKind, optional
        How ``omega`` is read; degree-1 forms in 2D must say.
    order : int, default 4
        Quadrature degree, raised to twice the order of the star.
    """
    impl = _core.natural_load(space._impl, region._impl, omega, kind.value, _hodge(scheme), order)
    return Form._from_impl(space, impl)


class TopologicalPairing:
    """Metric-free duality pairing between a space and its dual.

    Mirror of :cpp:class:`declib::TopologicalPairing`.
    ``TopologicalPairing(V)(a, b)`` is the discrete :math:`\\int_M a \\wedge b`
    for ``a`` in ``V`` and ``b`` in ``V.dual_space()``, summed over the cells
    of the domain (see :class:`BoundaryTopologicalPairing` for the boundary).
    """

    def __init__(self, space: FormSpace):
        self.left = space
        self.right = space.dual_space()
        self._impl = _core.TopologicalPairing(space._impl)

    def __call__(self, a: Form, b: Form) -> float:
        return self._impl.pair(a._impl, b._impl)


class CrossPairing:
    """The cross pairing of the MGD bases, :math:`\\langle a, \\tilde b \\rangle_P = \\int_M R a \\wedge \\tilde R \\tilde b`.

    Mirror of :cpp:class:`declib::CrossPairing`. Pairs ``a`` in ``space`` with ``b`` in
    ``space.dual_space()`` through the MGD reconstructions of the given order (2, 4 or 6):
    :math:`\\sum_i s_i (P a)_i \\tilde b_i` with the cross pairing matrix :attr:`matrix` and the
    signs of :class:`TopologicalPairing`. The cross-paired star is symmetric in it.

    Parameters
    ----------
    space : FormSpace
        The space of the left argument, on either complex.
    order : int or HodgeOptions, default 4
        The order of the MGD bases, or the options of a cross-paired star:
        :meth:`HodgeOptions.mgd` with :attr:`GalerkinVariant.CROSS_PAIRED` (the same pairing as its
        order) or :meth:`HodgeOptions.collocation` with :attr:`CollocationVariant.CROSS_PAIRED`,
        whose pairing is the tensor product of the 1D deconvolutions. Other options raise
        ``TypeError``.
    """

    def __init__(self, space: FormSpace, order: int | HodgeOptions = 4):
        self.left = space
        self.right = space.dual_space()
        if isinstance(order, HodgeOptions):
            self._impl = _core.CrossPairing(space._impl, order._to_core())
        else:
            self._impl = _core.CrossPairing(space._impl, int(order))
        primal = space.complex is Complex.PRIMAL
        p, d = (self.left, self.right) if primal else (self.right, self.left)
        self.matrix = _Wrapped(p, d, self._impl.matrix())
        """The cross pairing matrix :math:`P`, from the primal-hosted space to the dual-hosted one."""

    def __call__(self, a: Form, b: Form) -> float:
        return self._impl.pair(a._impl, b._impl)


def _on_boundary(space: FormSpace) -> FormSpace:
    """The space itself if it is a boundary space, else its boundary space."""
    return space if space.is_boundary else space.boundary_space()


class InnerProduct:
    """The :math:`L^2` inner product :math:`(a, b) = \\langle a, \\star b \\rangle` on a space.

    Mirror of :cpp:class:`declib::InnerProduct`. Symmetric positive definite
    with the diagonal star; :attr:`mass` is the star as a linear operator.
    """

    def __init__(self, space: FormSpace, scheme: HodgeScheme | HodgeOptions = HodgeScheme.DIAGONAL):
        self.space = space
        self._impl = _core.InnerProduct(space._impl, _hodge(scheme))
        t = space.type
        rng = space.manifold.space(space.manifold.dimension - t.degree, t.orientation.opposite(), t.bundle)
        self.mass = _Wrapped(space, rng, self._impl.mass())

    def __call__(self, a: Form, b: Form) -> float:
        return self._impl.inner(a._impl, b._impl)

    def riesz(self, c: Form, r: Form | None = None) -> Form:
        """The Riesz representative :math:`r` of a covector or dual form :math:`c`: :math:`(r, u) = c(u)` for every :math:`u`.

        ``c`` is a coefficient covector in ``space`` (:math:`c(u) = c \\cdot u`, as
        :meth:`~declib.composed.ComposedFunctional.covector` gives) or a form of the dual space
        (:math:`c(u) = \\langle u, c \\rangle`, as :meth:`~declib.composed.ComposedFunctional.gradient`
        gives); :math:`r = \\star^{-1} c` with the signs of the pairing. Writes into ``r`` when given and
        returns it. The inverse star is diagonal for the diagonal star and a Krylov solve otherwise. See
        :cpp:func:`declib::InnerProduct::riesz`.
        """
        if r is None:
            return Form._from_impl(self.space, self._impl.riesz(c._impl))
        self._impl.riesz_into(c._impl, r._impl)
        return r


def riesz(c: Form, inner_product: InnerProduct) -> Form:
    """The Riesz representative of ``c`` in ``inner_product`` (:meth:`InnerProduct.riesz`)."""
    return inner_product.riesz(c)


class Trace(LinearOperator):
    """The trace :math:`\\operatorname{tr} : \\Lambda^k(M) \\to \\Lambda^k(\\partial M)`.

    Mirror of :cpp:class:`declib::Trace`. Restricts a form hosted on the
    primal complex to the primal cells in the boundary; its range is
    ``domain.boundary_space()`` and its transpose extends by zero.

    Parameters
    ----------
    domain : FormSpace
        Space of :math:`k`-forms, :math:`k \\le n-1`, hosted on the primal complex.
    """

    def __init__(self, domain: FormSpace):
        self.domain = domain
        self.range = domain.boundary_space()
        self._impl = _core.Trace(domain._impl)


class ProxyLocation(enum.Enum):
    """Where :class:`ProxyReconstruction` evaluates a form. Mirror of :cpp:enum:`declib::ProxyLocation`."""

    CELLS = "cells"
    """Centers of the primal :math:`n`-cells (the dual vertices). The default."""
    VERTICES = "vertices"
    """Primal vertices."""


def _binomial(n: int, k: int) -> int:
    b = 1
    for i in range(k):
        b = b * (n - i) // (i + 1)
    return b


class ProxyReconstruction(LinearOperator):
    r"""Point values of a :math:`k`-cochain: its components, or its vector proxy.

    Mirror of :cpp:class:`declib::ProxyReconstruction`. Evaluates the cubical
    Whitney form of the cochain at cell centers or vertices and returns a
    0-form there (hosted on the dual complex for cells, on the primal
    complex for vertices), which :class:`~declib.io.CheckpointFile` saves
    and :meth:`~declib.io.CheckpointFile.write_xdmf` exposes for plotting.
    The range takes values in ``Bundle.trivial(m * r)``, with :math:`m`
    components per fiber value (index ``b * r + c``), or is scalar when
    :math:`m r = 1`.

    Second order accurate on uniform grids away from non-periodic
    boundaries, first order in the boundary layer. With ``order`` 4 or 6
    the cochain is reconstructed in the mimetic Galerkin difference (MGD)
    basis of degree ``order - 1`` that the Galerkin Hodge star of that
    order uses (:meth:`~declib.operators.HodgeOptions.mgd`): accurate to
    that order on periodic axes; next to walls :math:`p + 1` for 0-forms
    and :math:`p` for the other degrees (:math:`p = \text{order} - 1`).
    It needs at least ``order`` cells per bounded axis. On a mapped geometry the
    reference proxy is mapped with the Piola map of the reading
    (:math:`J^{-T}` for a 1-form, :math:`J / \det J` for a flux).

    Parameters
    ----------
    domain : FormSpace
        Space of the cochains (not a boundary space).
    kind : FieldKind
        ``COMPONENTS`` for the :math:`\binom{n}{k}` coefficients in the basis
        :math:`dx^I` (any degree except 1-forms in 2D), ``ONE_FORM`` for the
        vector :math:`u` of a 1-form :math:`u^\flat`, ``N_MINUS_ONE_FORM`` for
        the flux vector :math:`F` of an :math:`(n-1)`-form :math:`i_F \mathrm{vol}`.
    at : ProxyLocation, default ProxyLocation.CELLS
        Cell centers or vertices.
    order : int, default 2
        2 (cubical Whitney forms), 4 or 6 (MGD basis).

    Examples
    --------
    >>> R = ProxyReconstruction(V1, FieldKind.ONE_FORM)   # doctest: +SKIP
    >>> u_cells = R(u)                                     # doctest: +SKIP
    """

    def __init__(
        self, domain: FormSpace, kind: FieldKind, at: ProxyLocation = ProxyLocation.CELLS, order: int = 2
    ):
        self._impl = _core.ProxyReconstruction(domain._impl, kind.value, at.value, order)
        M = domain.manifold
        n, k, r = M.dimension, domain.type.degree, domain.type.bundle.rank
        m = _binomial(n, k) if kind is FieldKind.COMPONENTS else n
        target = Complex.DUAL if at is ProxyLocation.CELLS else Complex.PRIMAL
        o = Orientation.STRAIGHT if M.mapping.host(Orientation.STRAIGHT) is target else Orientation.TWISTED
        self.domain = domain
        self.range = M.space(0, o, Bundle.scalar() if m * r == 1 else Bundle.trivial(m * r))
        self.kind = kind
        """The reading of the cochain."""
        self.location = at
        """Where the values are reconstructed."""
        self.components = m
        """Number of components per fiber value."""
        self.order = order
        """Order of the reconstruction (2, 4 or 6)."""


class VelocityGradient(LinearOperator):
    r"""The velocity gradient :math:`\partial_b X^a` at the centers of the cells of a space.

    Mirror of :cpp:class:`declib::VelocityGradient`. The domain is the space
    of :math:`X` (a twisted :math:`(n-1)`-form or a straight vector-valued
    0-form); the range has the cells, degree and orientation of ``target``
    and values in ``Bundle.trivial(n * n)`` (scalar in 1D), with
    :math:`\partial_b X^a` at component ``a * n + b``. The values are point
    values at the cell centers. Second order on uniform grids and exact for
    affine :math:`X`, up to the boundary. On a
    :class:`~declib.geometry.MappedGeometry` the differences are taken on the
    reference grid and the chain rule with the inverse Jacobian of the map
    gives the physical gradient: second order on smooth maps, exact for
    affine :math:`X` on affine maps.
    :class:`LieDerivative` uses it for forms valued in the tangent and
    cotangent bundles.

    Parameters
    ----------
    vector_space : FormSpace
        Space of the vector field.
    target : FormSpace
        Space whose cells receive the gradient.
    order : int
        2 (the default), or 4 for the averages over the cells to fourth order. Order 4 needs at least five
        cells per axis and two ghost layers, and a vector velocity on a mapped geometry.
    """

    def __init__(self, vector_space: FormSpace, target: FormSpace, order: int = 2):
        self._impl = _core.VelocityGradient(vector_space._impl, target._impl, order)
        M = target.manifold
        n, t = M.dimension, target.type
        self.domain = vector_space
        self.range = M.space(t.degree, t.orientation, Bundle.scalar() if n == 1 else Bundle.trivial(n * n))


def reconstruct_proxy(
    form: Form, kind: FieldKind, at: ProxyLocation = ProxyLocation.CELLS, order: int = 2
) -> Form:
    """The proxy of ``form`` read as ``kind`` at ``at``, as a new form.

    Shorthand for ``ProxyReconstruction(form.space, kind, at, order)(form)``;
    see :class:`ProxyReconstruction` and :cpp:func:`declib::reconstruct_proxy`.
    """
    return ProxyReconstruction(form.space, kind, at, order)(form)


class BoundaryTopologicalPairing:
    """The topological pairing on the boundary, :math:`\\int_{\\partial M} a \\wedge b`.

    Mirror of :cpp:class:`declib::BoundaryTopologicalPairing`. Pairs a
    boundary space (see :meth:`declib.forms.FormSpace.boundary_space`) with
    its ``dual_space()``, so that
    :math:`\\langle d a, b \\rangle = (-1)^{k+1} \\langle a, d b \\rangle + \\langle \\operatorname{tr} a, b|_\\partial \\rangle_\\partial`
    exactly. A domain space may be passed for its boundary space, and
    domain forms are read through :meth:`declib.forms.Form.boundary_values`.
    """

    def __init__(self, space: FormSpace):
        self.left = _on_boundary(space)
        self.right = self.left.dual_space()
        self._impl = _core.BoundaryTopologicalPairing(space._impl)

    def __call__(self, a: Form, b: Form) -> float:
        return self._impl.pair(a._impl, b._impl)


class BoundaryHodgeStar(LinearOperator):
    """The Hodge star of the boundary, :math:`\\Lambda^k(\\partial M) \\to \\tilde\\Lambda^{n-1-k}(\\partial M)`.

    Mirror of :cpp:class:`declib::BoundaryHodgeStar`. With the diagonal
    scheme a diagonal linear operator between boundary spaces, the ratio of
    codimension-1 measures of the boundary dual cells and the primal boundary
    cells; it can be assembled and inverted exactly. The Galerkin, discrete
    geometric and metric-averaged schemes give the codimension-1 star of the
    same scheme on curved or non-orthogonal boundaries: a sparse symmetric
    positive definite matrix from primal-hosted forms, its inverse (a CG
    solve) from dual-hosted ones. The SBP variant of the high-order star
    (``HodgeOptions.high_order(order, HighOrderVariant.SBP)``) gives, on
    each face, the tensor product of its edge and vertex factors along the
    tangential axes: sparse and symmetric positive definite from
    primal-hosted forms of every degree, a CG solve the other way
    (rectilinear geometries, uniform layouts). The collocation scheme
    (``HodgeOptions.collocation(order)``) gives, on each face, the mass form
    of its domain star with the surface metric and the metric stencil of the
    options: sparse and symmetric positive definite from primal-hosted forms
    on every map, equal to the SBP boundary star without cross terms. The
    Galerkin scheme of order 4 or 6 (``HodgeOptions.mgd(order)``) gives, on
    each face, the MGD mass matrix of the face with its surface metric:
    sparse and symmetric positive definite in every degree from
    primal-hosted forms, the same for both variants. A domain space may be
    passed for its boundary space.

    Parameters
    ----------
    domain : FormSpace
        A boundary space, or a domain space whose boundary space is used.
    scheme : HodgeScheme or HodgeOptions, default HodgeScheme.DIAGONAL
        The discretization.
    """

    def __init__(self, domain: FormSpace, scheme: HodgeScheme | HodgeOptions = HodgeScheme.DIAGONAL):
        self.domain = _on_boundary(domain)
        t = self.domain.type
        n = domain.manifold.dimension
        self.range = domain.manifold.boundary_space(n - 1 - t.degree, t.orientation.opposite(), t.bundle)
        self.scheme = scheme
        self._impl = _core.BoundaryHodgeStar(domain._impl, _hodge(scheme))


class BoundaryExteriorDerivative(LinearOperator):
    r"""The exterior derivative on the boundary, :math:`d_\partial : \Lambda^k(\partial M) \to \Lambda^{k+1}(\partial M)`.

    Mirror of :cpp:class:`declib::BoundaryExteriorDerivative`. Acts on boundary
    spaces of degree :math:`k \le n-2` hosted on either complex, and
    satisfies :math:`d_\partial d_\partial = 0`, the discrete Stokes theorem on
    the boundary cells, and :math:`d_\partial \operatorname{tr} = \operatorname{tr} d`
    for forms hosted on the primal complex. A domain space may be passed for
    its boundary space.

    Examples
    --------
    >>> B = M.space(0, Orientation.STRAIGHT).boundary_space()   # doctest: +SKIP
    >>> dg = BoundaryExteriorDerivative(B)(B.from_function(f))  # doctest: +SKIP
    """

    def __init__(self, domain: FormSpace):
        self._impl = _core.BoundaryExteriorDerivative(domain._impl)  # validates the degree
        self.domain = _on_boundary(domain)
        t = self.domain.type
        self.range = domain.manifold.boundary_space(t.degree + 1, t.orientation, t.bundle)


class BoundaryMean(LinearOperator):
    r"""The mean of a boundary 0-form over the two ends of every boundary 1-cell.

    Mirror of :cpp:class:`declib::BoundaryMean`. A coefficient for boundary
    1-forms: it takes out the orientation that the values of a 0-form hosted
    on the dual complex carry, so the mean of the constant 1 is 1, and
    ``BoundaryMean(B)(a)`` times ``BoundaryExteriorDerivative(B)(b)`` is the
    boundary 1-form :math:`a\, db`. Takes a boundary space of 0-forms on
    either complex (or a domain space, for its boundary space).
    """

    def __init__(self, domain: FormSpace):
        self._impl = _core.BoundaryMean(domain._impl)  # validates the degree and the dimension
        self.domain = _on_boundary(domain)
        t = self.domain.type
        self.range = domain.manifold.boundary_space(1, t.orientation, t.bundle)


class BoundaryInnerProduct:
    """The :math:`L^2` inner product on the boundary, :math:`\\langle a, \\star_\\partial b \\rangle_\\partial`.

    Mirror of :cpp:class:`declib::BoundaryInnerProduct`. Symmetric positive
    definite on a boundary space; :attr:`mass` is the boundary star
    (:class:`BoundaryHodgeStar` of ``scheme``). Domain spaces and forms are
    accepted as for :class:`BoundaryTopologicalPairing`.
    """

    def __init__(self, space: FormSpace, scheme: HodgeScheme | HodgeOptions = HodgeScheme.DIAGONAL):
        self.space = _on_boundary(space)
        self._impl = _core.BoundaryInnerProduct(space._impl, _hodge(scheme))
        t = self.space.type
        n = space.manifold.dimension
        rng = space.manifold.boundary_space(n - 1 - t.degree, t.orientation.opposite(), t.bundle)
        self.mass = _Wrapped(self.space, rng, self._impl.mass())

    def __call__(self, a: Form, b: Form) -> float:
        return self._impl.inner(a._impl, b._impl)


class BilinearOperator:
    """A bilinear map :math:`B : U \\times V \\to W`.

    Mirror of :cpp:class:`declib::BilinearOperator`. Call it as
    ``B(a, b)``; freeze one argument with :meth:`fix_left` or
    :meth:`fix_right` to get a :class:`LinearOperator`.
    """

    left: FormSpace
    """Space of the first argument."""
    right: FormSpace
    """Space of the second argument."""
    range: FormSpace
    """Space of the result."""

    def __call__(self, a: Form, b: Form) -> Form:
        """Apply to two forms, or build an expression node when they are :class:`~declib.composed.Expr`."""
        if not isinstance(a, Form) or not isinstance(b, Form):
            from declib.composed import Expr

            return Expr._apply_bilinear(self, a, b)
        c = self.range.zeros()
        self._impl.apply(a._impl, b._impl, c._impl)
        return c

    def fix_left(self, a: Form) -> LinearOperator:
        """The linear operator :math:`b \\mapsto B(a, b)`; follows later changes to ``a``."""
        return _Wrapped(self.right, self.range, self._impl.fix_left(a._impl))

    def fix_right(self, b: Form) -> LinearOperator:
        """The linear operator :math:`a \\mapsto B(a, b)`; follows later changes to ``b``."""
        return _Wrapped(self.left, self.range, self._impl.fix_right(b._impl))

    def jacobian(self, a: Form, b: Form) -> MultiOperator:
        """The Jacobian :math:`[\\partial_a B \\;\\; \\partial_b B]` at ``(a, b)`` as a 1x2 :class:`MultiOperator`.

        Its blocks are the exact derivatives (:meth:`fix_right` ``(b)`` and :meth:`fix_left` ``(a)`` for a
        bilinear operator; for an interior product of a scheme differentiable in the form, its
        :meth:`InteriorProduct.derivative_in_form`); its domain has components ``"left"`` and ``"right"``.
        Raises ``TypeError`` when an exact derivative is not available (interior products not linear in
        the vector field, or not differentiable in the form); use :meth:`approximate_jacobian` then. Follows
        later changes to ``a`` and ``b``. See
        :cpp:func:`declib::BilinearOperator::jacobian`.
        """
        return self._block_jacobian(a, b, False)

    def approximate_jacobian(self, a: Form, b: Form) -> MultiOperator:
        """The approximate Jacobian at ``(a, b)``; a block the approximation drops is ``None``.

        See :cpp:func:`declib::BilinearOperator::approximate_jacobian`.
        """
        return self._block_jacobian(a, b, True)

    @property
    def is_linear_in_left(self) -> bool:
        """True when :math:`B(a, b)` is linear in :math:`a`."""
        return self._impl.is_linear_in_left()

    @property
    def is_linear_in_right(self) -> bool:
        """True when :math:`B(a, b)` is linear in :math:`b`."""
        return self._impl.is_linear_in_right()

    def differentiability(self, argument: int, order: int = 1):
        """The :class:`~declib.composed.DerivativeQuality` of the derivatives of order ``order`` in ``argument`` (0 or 1).

        See :cpp:func:`declib::BilinearOperator::differentiability`.
        """
        from declib.composed import DerivativeQuality

        return DerivativeQuality(self._impl.differentiability(argument, order))

    def has_second_derivative(self, s: int, t: int) -> bool:
        """Whether :meth:`apply_second_derivative` is available for the arguments ``s`` and ``t`` (0 or 1).

        See :cpp:func:`declib::BilinearOperator::has_second_derivative`.
        """
        return self._impl.has_second_derivative(s, t)

    def apply_second_derivative(self, s: int, t: int, a: Form, b: Form, v: Form, u: Form) -> Form:
        """The second derivative at ``(a, b)`` with ``v`` in argument ``s`` and ``u`` in argument ``t``.

        See :cpp:func:`declib::BilinearOperator::apply_second_derivative`.
        """
        y = self.range.zeros()
        self._impl.apply_second_derivative(s, t, a._impl, b._impl, v._impl, u._impl, y._impl)
        return y

    def apply_second_derivative_transpose(self, s: int, t: int, a: Form, b: Form, v: Form, w: Form) -> Form:
        """The second-order adjoint: the transpose into argument ``t`` of the second derivative along ``v`` in
        argument ``s``, applied to ``w`` (a coefficient covector).

        See :cpp:func:`declib::BilinearOperator::apply_second_derivative_transpose`.
        """
        z = (self.left if t == 0 else self.right).zeros()
        self._impl.apply_second_derivative_transpose(s, t, a._impl, b._impl, v._impl, w._impl, z._impl)
        return z

    @property
    def has_piecewise_jacobian_left(self) -> bool:
        """Whether :meth:`piecewise_jacobian_left` is available (exact, or the derivative of the active branch)."""
        return self._impl.has_piecewise_jacobian_left()

    @property
    def has_piecewise_jacobian_right(self) -> bool:
        """Whether :meth:`piecewise_jacobian_right` is available (exact, or the derivative of the active branch)."""
        return self._impl.has_piecewise_jacobian_right()

    def piecewise_jacobian_left(self, a: Form, b: Form) -> LinearOperator:
        """The derivative in ``a`` at ``(a, b)``: exact where there is one, else that of the active branch.

        See :cpp:func:`declib::BilinearOperator::piecewise_jacobian_left`.
        """
        return _Wrapped(self.left, self.range, self._impl.piecewise_jacobian_left(a._impl, b._impl))

    def piecewise_jacobian_right(self, a: Form, b: Form) -> LinearOperator:
        """The derivative in ``b`` at ``(a, b)``: exact where there is one, else that of the active branch.

        See :cpp:func:`declib::BilinearOperator::piecewise_jacobian_right`.
        """
        return _Wrapped(self.right, self.range, self._impl.piecewise_jacobian_right(a._impl, b._impl))

    def _block_jacobian(self, a: Form, b: Form, approximate: bool) -> MultiOperator:
        impl = _core.bilinear_jacobian(self._impl, a._impl, b._impl, approximate)
        return MultiOperator._from_impl(MultiFormSpace._from_impl([self.left, self.right], impl.domains()),
                                        MultiFormSpace._from_impl([self.range], impl.ranges()), impl)


class _WrappedBilinear(BilinearOperator):
    def __init__(self, left: FormSpace, right: FormSpace, range: FormSpace, impl, keep=()):
        self.left, self.right, self.range, self._impl, self._keep = left, right, range, impl, keep


def transpose_left(B: BilinearOperator) -> BilinearOperator:
    """The transpose of ``B`` in its first argument: :math:`T(b, w) = B(\\cdot, b)^T w`.

    A bilinear operator :math:`V \\times W \\to U` for :math:`B : U \\times V \\to W`; as an
    expression node it applies the transpose of an operator that depends on the state. Raises
    ``TypeError`` when ``B`` is not linear in its first argument. See :cpp:func:`declib::transpose_left`.
    """
    return _WrappedBilinear(B.right, B.range, B.left, B._impl.transpose_left(), (B,))


def transpose_right(B: BilinearOperator) -> BilinearOperator:
    """The transpose of ``B`` in its second argument: :math:`T(a, w) = B(a, \\cdot)^T w`.

    See :func:`transpose_left` and :cpp:func:`declib::transpose_right`.
    """
    return _WrappedBilinear(B.left, B.range, B.right, B._impl.transpose_right(), (B,))


class FiberProduct(enum.Enum):
    """Pointwise product of fibers used by :class:`Wedge`. Mirror of :cpp:class:`declib::FiberProduct`."""

    SCALAR = "scalar"
    """Ordinary multiplication of scalar forms."""
    SCALE = "scale"
    """Scalar times vector."""
    DOT = "dot"
    """Dot product of equal-rank fibers."""
    CROSS = "cross"
    """Cross product of rank-3 fibers."""


class BoundaryValues(enum.Enum):
    """Values a product gives a dual-hosted result on extended dual boundary cells.

    Mirror of :cpp:enum:`declib::BoundaryValues`.
    """

    TRACE = "trace"
    """The product of the arguments' values on the boundary (default)."""
    NONE = "none"
    """Leave the boundary data of the result as they are."""


class CupProduct:
    """The cubical cup product of straight forms. Mirror of :cpp:class:`declib::CupProduct`.

    Metric-free with an exact Leibniz rule. ``symmetrized=True`` averages
    with the opposite-corner product, which keeps the Leibniz rule and makes
    the product graded commutative. On the dual complex, ``boundary_values``
    says whether the result gets natural boundary data (the same formula on
    the extended dual boundary cells).
    """

    _scheme = "cup"

    def __init__(self, symmetrized: bool = False, boundary_values: BoundaryValues = BoundaryValues.TRACE):
        self.symmetrized = symmetrized
        self.boundary_values = boundary_values

    @property
    def name(self) -> str:
        """``cup`` or ``cup-symmetrized``."""
        return "cup-symmetrized" if self.symmetrized else "cup"

    exact_leibniz = True
    """The Leibniz rule holds to round-off."""

    exact_frobenius = False
    """The scheme has no products with twisted forms (see :class:`AdjointCup`)."""

    @property
    def exact_graded_commutativity(self) -> bool:
        """True for the symmetrized variant."""
        return self.symmetrized


class AdjointCup:
    """Product of a straight and a twisted form, the pairing adjoint of the cup product.

    Mirror of :cpp:class:`declib::AdjointCup`. For a straight ``b`` and a
    twisted ``c``, ``b ^ c`` is the twisted form with
    ``<a, b ^ c> = <a cup b, c>`` for every straight ``a`` (topological
    pairing); ``c ^ b = (-1)^(kl) b ^ c``. The result lives on the complex
    that hosts twisted forms. Metric-free, with exact Frobenius and Leibniz
    identities.

    Parameters
    ----------
    symmetrized : bool, default True
        Adjoint of the symmetrized cup (second order) or of the plain cup
        (associative with it, first order; periodic axes only, since its
        rows next to walls are not consistent).
    boundary_values : BoundaryValues, default BoundaryValues.TRACE
        Natural boundary data of a dual-hosted result.
    """

    _scheme = "adjoint-cup"

    def __init__(self, symmetrized: bool = True, boundary_values: BoundaryValues = BoundaryValues.TRACE):
        self.symmetrized = symmetrized
        self.boundary_values = boundary_values

    @property
    def name(self) -> str:
        """``adjoint-cup`` or ``adjoint-cup-plain``."""
        return "adjoint-cup" if self.symmetrized else "adjoint-cup-plain"

    exact_leibniz = True
    """The Leibniz rule holds to round-off."""

    exact_graded_commutativity = True
    """The twisted-first product is defined by graded commutativity."""

    exact_frobenius = True
    """``<a, b ^ c> = <a cup b, c>`` holds to round-off."""


class WhitneyCup:
    """Product of two twisted forms from Whitney triple forms.

    Mirror of :cpp:class:`declib::WhitneyCup`. For twisted ``a`` and ``b``,
    ``a ^ b`` is the straight form with
    ``<a ^ b, c> = sum_Q int_Q W(a) ^ W(b) ^ W(c)`` for every twisted ``c``
    (topological pairing), where ``W`` is the cubical Whitney interpolation
    on the complex that hosts twisted forms and ``Q`` runs over its top
    cells. The result lives on the complex that hosts straight forms.
    Metric-free and second order, with exact Leibniz, graded commutativity
    and Frobenius identities; not associative. ``1 ^ x`` is a cochain map
    from twisted to straight forms (the TRiSK ``R`` and C-grid average in
    2D).

    Parameters
    ----------
    boundary_values : BoundaryValues, default BoundaryValues.TRACE
        Natural boundary data of a dual-hosted result
        (``GridMapping.twisted_on_primal``).
    """

    _scheme = "whitney-cup"
    symmetrized = False

    def __init__(self, boundary_values: BoundaryValues = BoundaryValues.TRACE):
        self.boundary_values = boundary_values

    @property
    def name(self) -> str:
        """``whitney-cup``."""
        return "whitney-cup"

    exact_leibniz = True
    """The Leibniz rule holds to round-off."""

    exact_graded_commutativity = True
    """``a ^ b = (-1)^(kl) b ^ a`` holds to round-off."""

    exact_frobenius = True
    """``<a ^ b, c> = <a, b ^ c>`` holds to round-off."""


def _fiber_result(fiber: FiberProduct, a: Bundle, b: Bundle) -> Bundle:
    if fiber == FiberProduct.SCALAR or fiber == FiberProduct.DOT:
        return Bundle.scalar()
    if fiber == FiberProduct.SCALE:
        return b
    return a if a.kind == b.kind else Bundle.trivial(3)


class Wedge(BilinearOperator):
    """Wedge product :math:`\\Lambda^k \\times \\Lambda^l \\to \\Lambda^{k+l}`.

    Mirror of :cpp:class:`declib::Wedge`.

    Parameters
    ----------
    left, right : FormSpace
        Argument spaces: two straight forms for :class:`CupProduct`, one
        straight and one twisted form for :class:`AdjointCup`, two twisted
        forms for :class:`WhitneyCup`.
    scheme : CupProduct, AdjointCup or WhitneyCup
        Discretization.
    fiber : FiberProduct, default FiberProduct.SCALAR
        Product of the fibers for bundle-valued forms.
    """

    def __init__(self, left: FormSpace, right: FormSpace, scheme: "CupProduct | AdjointCup | WhitneyCup",
                 fiber: FiberProduct = FiberProduct.SCALAR):
        self.left, self.right, self.scheme = left, right, scheme
        self._impl = _core.Wedge(left._impl, right._impl, scheme._scheme, scheme.symmetrized,
                                 scheme.boundary_values.value, fiber.value)
        lt, rt = left.type, right.type
        self.range = left.manifold.space(lt.degree + rt.degree, Orientation.STRAIGHT
                                         if lt.orientation == rt.orientation else Orientation.TWISTED,
                                         _fiber_result(fiber, lt.bundle, rt.bundle))


class Reconstruction(enum.Enum):
    """Face reconstruction of the extrusion interior product. Mirror of :cpp:enum:`declib::Reconstruction`."""

    CENTERED = "centered"
    """Centered interpolation of the cell densities, bilinear and non-dissipative.

    The average of the two neighbouring cells (order 2), or with ``centered_order`` 4 or 6
    (:class:`ExtrusionScheme`) the point value at the face of the polynomial of the 4 or 6 cells around it
    (lower orders within 2 cells of a wall). See :cpp:enumerator:`declib::Reconstruction::Centered`."""
    UPWIND = "upwind"
    """The upwind cell. First order."""
    WENO3 = "weno3"
    """Third-order WENO from the upwind side."""
    WENO5 = "weno5"
    """Fifth-order WENO from the upwind side."""
    WENO = "weno"
    """The WENO family, with the order and nonlinear weight rule from :class:`ReconstructionOptions`.
    With :attr:`WenoWeights.JIANG_SHU` and the domain-mean epsilon it equals :attr:`WENO3` and
    :attr:`WENO5` to round-off; order 7 is WENO7 (every rule but CU6); order 6 is WENO-CU6
    (:attr:`WenoWeights.CENTRAL_UPWIND`). Orders 3 and 5 also on the block stencils."""
    TENO = "teno"
    """Targeted ENO of order 5, 6 or 8 (Fu, Hu and Adams 2016), with the cutoff and parameters from
    :class:`ReconstructionOptions`. TENO6 and TENO8 read downwind cells. See
    :cpp:enumerator:`declib::Reconstruction::TENO`. TENO5 also on the block stencils."""
    ADAPTIVE_ORDER = "adaptive_order"
    """Adaptive-order WENO of order 5 (:class:`AdaptiveOrderScheme`): a big stencil and
    smaller candidates with free positive linear weights. See
    :cpp:enumerator:`declib::Reconstruction::AdaptiveOrder`. Pencil stencils only."""
    LIMITED = "limited"
    """TVD (MUSCL) limited linear reconstruction with the :class:`SlopeLimiter` of
    :class:`ReconstructionOptions`. Second order. See :cpp:enumerator:`declib::Reconstruction::Limited`.
    Pencil stencils only."""
    MP5 = "mp5"
    """MP5 of Suresh and Huynh (1997), the fifth-order linear value clipped into the
    monotonicity-preserving interval. See :cpp:enumerator:`declib::Reconstruction::MP5`. Pencil stencils
    only."""
    PPM = "ppm"
    """The edge value of the piecewise parabolic method with the extremum-preserving limiter of Colella and
    Sekora (2008). See :cpp:enumerator:`declib::Reconstruction::PPM`. Pencil stencils only."""


class SlopeLimiter(enum.Enum):
    """The slope limiter of :attr:`Reconstruction.LIMITED`. Mirror of :cpp:enum:`declib::SlopeLimiter`.

    (Minmod and van Leer were removed: monotonized central, Koren and superbee were more accurate on every
    benchmark of the reconstruction study.)"""

    MONOTONIZED_CENTRAL = "mc"
    """Van Leer's monotonized central limiter, :math:`\\operatorname{minmod}(2 s_-, (s_- + s_+)/2, 2 s_+)`."""
    KOREN = "koren"
    """Koren's limiter, :math:`\\operatorname{minmod}(2 s_+, (s_- + 2 s_+)/3, 2 s_-)`, the third-order
    upwind-biased slope where it is allowed."""
    SUPERBEE = "superbee"
    """Roe's superbee, the most compressive."""


class BlockLimiter(enum.Enum):
    """The gradient limiter of :attr:`Reconstruction.LIMITED` on :attr:`ExtrusionStencil.BLOCK`: the gradient of
    the linear least-squares polynomial of the :math:`3^n` block is scaled by the smallest factor over the
    vertices of the upwind cell. Mirror of :cpp:enum:`declib::BlockLimiter`. (Venkatakrishnan's limiter and
    MLP-u1 were removed: the first was more diffusive and left the bounds, the second gave Barth and
    Jespersen's results at a higher cost.)"""

    BARTH_JESPERSEN = "barth_jespersen"
    """The limiter of Barth and Jespersen (1989) with the bounds of the whole block, so face values stay in
    its range."""


class WenoWeights(enum.Enum):
    """The nonlinear weight rule of the WENO family. Mirror of :cpp:enum:`declib::WenoWeights`.

    Z and Z+ need every candidate; at faces next to a wall where some are dropped the weights are Jiang
    and Shu's. Z is the default. (The mapped weights of Henrick, Aslam and Powers were removed: Z had the
    same accuracy with less overshoot.)
    """

    JIANG_SHU = "jiang_shu"
    """The weights of Jiang and Shu, :math:`\\alpha_k = d_k / (\\epsilon + \\beta_k)^2`."""
    Z = "z"
    """The weights of Borges et al., :math:`\\alpha_k = d_k (1 + (\\tau / (\\beta_k + \\epsilon))^p)`
    (Don and Borges at order 3)."""
    Z_PLUS = "z_plus"
    """The weights of Acker, Borges and Costa,
    :math:`\\alpha_k = d_k (1 + ((\\tau + \\epsilon) / (\\beta_k + \\epsilon))^2
    + \\lambda (\\beta_k + \\epsilon) / (\\tau + \\epsilon))`."""
    CENTRAL_UPWIND = "central_upwind"
    """WENO-CU6 of Hu, Wang and Adams (order 6 only), with a downwind candidate and
    :math:`\\alpha_k = d_k (C + \\tau_6 / (\\beta_k + \\epsilon))^q`."""


class TenoCutoff(enum.Enum):
    """The cutoff of :attr:`Reconstruction.TENO`. Mirror of :cpp:enum:`declib::TenoCutoff`."""

    SHARP = "sharp"
    """Candidates with :math:`\\chi_k < C_T` are dropped (the papers' choice)."""
    SMOOTH = "smooth"
    """:math:`\\delta_k = \\chi_k^s / (\\chi_k^s + C_T^s)`: differentiable weights."""


class AdaptiveOrderScheme(enum.Enum):
    """The scheme of :attr:`Reconstruction.ADAPTIVE_ORDER`. Mirror of :cpp:enum:`declib::AdaptiveOrderScheme`.

    (WENO-ZQ and the one-dimensional multi-resolution WENO were removed: their weights are not scale
    invariant and overshot with either epsilon. The multi-resolution weights of
    :attr:`ExtrusionStencil.BLOCK` stay.)"""

    WENO_AO = "weno_ao"
    """WENO-AO(5,3) of Balsara, Garain and Shu (2016), with the big stencil and three parabolas,
    :math:`\\gamma_{Hi} = \\gamma_{Lo} = 0.85`."""
    CENTRAL_WENO_Z = "cweno_z"
    """CWENO-Z of Cravero, Puppo, Semplice and Visconti (2017), with the same candidates, :math:`\\gamma_{Hi} = 0.75`,
    parabola weights 1:2:1 and Z-type weights with :math:`\\tau = |\\beta_{-2..0} - \\beta_{0..2}|`."""


class EpsilonScale(enum.Enum):
    """How the reconstruction families scale their epsilon. Mirror of :cpp:enum:`declib::EpsilonScale`."""

    DOMAIN_MEAN = "domain_mean"
    """``weno_epsilon`` times the domain mean of the squared neighbour differences (scale invariant)."""
    FIXED = "fixed"
    """The constant ``fixed_epsilon`` (1e-40 by default)."""
    AUTO = "auto"
    """The default, the scale the reconstruction study measured best for the rule
    (:meth:`ReconstructionOptions.resolved_epsilon_scale`). Fixed for the Z weights of order 5 and 7, WENO-CU6,
    TENO and the adaptive-order family (also on the directional and sector candidates); domain mean for the
    Jiang-Shu and Z+ weights, for every rule of order 3 and on :attr:`ExtrusionStencil.BLOCK`."""


class ReconstructionOptions:
    """Order and parameters of the reconstruction families (:attr:`Reconstruction.WENO`,
    :attr:`Reconstruction.TENO`, :attr:`Reconstruction.ADAPTIVE_ORDER`) and of the limited
    reconstructions (:attr:`Reconstruction.LIMITED`, :attr:`Reconstruction.MP5`). Mirror of
    :cpp:struct:`declib::ReconstructionOptions`.

    Parameters
    ----------
    order : int
        Formal order on uniform cells: 3, 5, 7 or 6 (:attr:`WenoWeights.CENTRAL_UPWIND`) for the WENO
        family, 5, 6 or 8 for TENO, 5 for the adaptive-order family.
    weights : WenoWeights
        The nonlinear weight rule of the WENO family, Z by default (TENO and the adaptive-order family have
        their own weights and accept only the default or Jiang-Shu here).
    z_power : float
        Exponent :math:`p > 0` of :attr:`WenoWeights.Z` and :attr:`AdaptiveOrderScheme.CENTRAL_WENO_Z`.
    zplus_lambda : float
        :math:`\\lambda \\ge 0` of :attr:`WenoWeights.Z_PLUS`; 0 gives :math:`N_b^{-2/3}` per axis.
    epsilon_scale : EpsilonScale
        How epsilon is scaled; :attr:`EpsilonScale.AUTO` (default) picks it by rule
        (:meth:`resolved_epsilon_scale`).
    fixed_epsilon : float
        Epsilon of :attr:`EpsilonScale.FIXED`.
    gamma_constant : float
        :math:`C \\ge 0` of the smoothness measure :math:`(C + \\tau / (\\beta_k + \\epsilon))^q` of TENO
        and WENO-CU6; 0 gives the published value (1 for TENO, 20 for WENO-CU6).
    gamma_power : float
        Its exponent :math:`q \\ge 0`; 0 gives the published value (6 for TENO, 1 for WENO-CU6).
    teno_cutoff : float
        :math:`C_T` of TENO in :math:`[0, 1)`; 0 gives 1e-5, 1e-7 and 1e-8 for orders 5, 6 and 8.
    teno_cutoff_kind : TenoCutoff
        Sharp or smooth cutoff.
    teno_steepness : float
        Steepness :math:`s > 0` of :attr:`TenoCutoff.SMOOTH`.
    adaptive_cutoff : bool
        TENO-A: :math:`C_T` from a local scale-separation sensor (excludes ``teno_cutoff``). See
        :cpp:member:`declib::ReconstructionOptions::adaptive_cutoff`.
    adaptive : AdaptiveOrderScheme
        The scheme of :attr:`Reconstruction.ADAPTIVE_ORDER`.
    linear_weight_high : float
        :math:`\\gamma_{Hi}` of the big stencil in :math:`[0, 1)`; 0 gives the published value (0.85 for
        WENO-AO, 0.75 for CWENO-Z).
    linear_weight_low : float
        :math:`\\gamma_{Lo}`, the central parabola's share (WENO-AO, CWENO-Z) in :math:`[0, 1)`; 0 gives 0.85
        (WENO-AO) and 0.5 (CWENO-Z).
    limiter : SlopeLimiter
        The slope limiter of :attr:`Reconstruction.LIMITED` on pencil stencils.
    block_limiter : BlockLimiter
        The gradient limiter of :attr:`Reconstruction.LIMITED` on :attr:`ExtrusionStencil.BLOCK`.
    monotonicity_preserving : bool
        MP-WENO (Balsara and Shu 2000): clip the face value of a family into the monotonicity-preserving
        interval of MP5. See :cpp:member:`declib::ReconstructionOptions::monotonicity_preserving`.
    mp_alpha : float
        :math:`\\alpha > 0` of the monotonicity-preserving interval (MP5 and the MP clip).
    bvd : bool
        THINC-BVD (Sun, Inaba and Xiao 2016): at each cell, take the THINC face values instead of the
        rule's when they give the smaller total boundary variation at the cell's two faces. Families up to
        order 6 and the limited reconstructions; reads three cells on each side (``stencil_width`` 4); only
        on uniform cells away from walls, elsewhere the rule's value stands. After the domain-mean epsilon it
        amplifies the small oscillations a rule of order 5 or 6 leaves next to discontinuities, so such a
        rule needs the fixed epsilon (the default for Z, WENO-CU6, TENO and the adaptive-order family) or
        the MP clip (``ValueError`` otherwise); order 3 and the limited reconstructions take it as they
        are. See
        :cpp:member:`declib::ReconstructionOptions::bvd`.
    thinc_beta : float
        Steepness :math:`\\beta > 0` of the THINC function (``bvd`` only).
    """

    def __init__(self, order: int = 5, weights: WenoWeights = WenoWeights.Z, z_power: float = 2.0,
                 zplus_lambda: float = 0.0, epsilon_scale: EpsilonScale = EpsilonScale.AUTO,
                 fixed_epsilon: float = 1e-40, gamma_constant: float = 0.0, gamma_power: float = 0.0,
                 teno_cutoff: float = 0.0, teno_cutoff_kind: TenoCutoff = TenoCutoff.SHARP,
                 teno_steepness: float = 4.0, adaptive_cutoff: bool = False,
                 adaptive: AdaptiveOrderScheme = AdaptiveOrderScheme.WENO_AO, linear_weight_high: float = 0.0,
                 linear_weight_low: float = 0.0, limiter: SlopeLimiter = SlopeLimiter.MONOTONIZED_CENTRAL,
                 monotonicity_preserving: bool = False, mp_alpha: float = 4.0, bvd: bool = False,
                 thinc_beta: float = 1.6, block_limiter: BlockLimiter = BlockLimiter.BARTH_JESPERSEN):
        if order not in (3, 5, 6, 7, 8):
            raise ValueError("the reconstruction families have orders 3, 5, 6, 7 (WENO), 5, 6, 8 (TENO) "
                             "and 5 (adaptive order)")
        if not z_power > 0:
            raise ValueError("z_power must be positive")
        if z_power != 2 and weights != WenoWeights.Z and adaptive != AdaptiveOrderScheme.CENTRAL_WENO_Z:
            raise ValueError("z_power applies to WenoWeights.Z and AdaptiveOrderScheme.CENTRAL_WENO_Z only")
        if not zplus_lambda >= 0:
            raise ValueError("zplus_lambda must not be negative")
        if zplus_lambda != 0 and weights != WenoWeights.Z_PLUS:
            raise ValueError("zplus_lambda applies to WenoWeights.Z_PLUS only")
        if not fixed_epsilon > 0:
            raise ValueError("fixed_epsilon must be positive")
        if not gamma_constant >= 0:
            raise ValueError("gamma_constant must not be negative")
        if not gamma_power >= 0:
            raise ValueError("gamma_power must not be negative")
        if not 0 <= teno_cutoff < 1:
            raise ValueError("teno_cutoff must be in [0, 1)")
        if not teno_steepness > 0:
            raise ValueError("teno_steepness must be positive")
        if teno_steepness != 4 and teno_cutoff_kind != TenoCutoff.SMOOTH:
            raise ValueError("teno_steepness applies to TenoCutoff.SMOOTH only")
        if adaptive_cutoff and teno_cutoff != 0:
            raise ValueError("an adaptive cutoff sets C_T itself; leave teno_cutoff at 0")
        if not 0 <= linear_weight_high < 1:
            raise ValueError("linear_weight_high must be in [0, 1)")
        if not 0 <= linear_weight_low < 1:
            raise ValueError("linear_weight_low must be in [0, 1)")
        if not mp_alpha > 0:
            raise ValueError("mp_alpha must be positive")
        if not thinc_beta > 0:
            raise ValueError("thinc_beta must be positive")
        if thinc_beta != 1.6 and not bvd:
            raise ValueError("thinc_beta applies to bvd only")
        self.order = order
        self.weights = weights
        self.z_power = z_power
        self.zplus_lambda = zplus_lambda
        self.epsilon_scale = epsilon_scale
        self.fixed_epsilon = fixed_epsilon
        self.gamma_constant = gamma_constant
        self.gamma_power = gamma_power
        self.teno_cutoff = teno_cutoff
        self.teno_cutoff_kind = teno_cutoff_kind
        self.teno_steepness = teno_steepness
        self.adaptive_cutoff = adaptive_cutoff
        self.adaptive = adaptive
        self.linear_weight_high = linear_weight_high
        self.linear_weight_low = linear_weight_low
        self.limiter = limiter
        self.monotonicity_preserving = monotonicity_preserving
        self.mp_alpha = mp_alpha
        self.block_limiter = block_limiter
        self.bvd = bvd
        self.thinc_beta = thinc_beta

    def resolved_epsilon_scale(self, reconstruction: "Reconstruction",
                               stencil: "ExtrusionStencil | None" = None) -> EpsilonScale:
        """The epsilon scale the family ``reconstruction`` uses on ``stencil`` (default pencils):
        ``epsilon_scale``, or for :attr:`EpsilonScale.AUTO` the scale it stands
        for. See
        :cpp:func:`declib::resolved_epsilon_scale`."""
        if self.epsilon_scale != EpsilonScale.AUTO:
            return self.epsilon_scale
        return self._automatic_epsilon_scale(reconstruction, stencil)

    def _automatic_epsilon_scale(self, reconstruction: "Reconstruction",
                                 stencil: "ExtrusionStencil | None" = None) -> EpsilonScale:
        """The scale :attr:`EpsilonScale.AUTO` stands for, whatever :attr:`epsilon_scale` is set to."""
        if (stencil is not None and stencil == ExtrusionStencil.BLOCK) or self.order == 3:
            return EpsilonScale.DOMAIN_MEAN
        if reconstruction == Reconstruction.WENO:
            return (EpsilonScale.FIXED if self.weights in (WenoWeights.Z, WenoWeights.CENTRAL_UPWIND)
                    else EpsilonScale.DOMAIN_MEAN)
        if reconstruction in (Reconstruction.TENO, Reconstruction.ADAPTIVE_ORDER):
            return EpsilonScale.FIXED
        return EpsilonScale.DOMAIN_MEAN

    def _teno_options(self) -> bool:
        return (self.teno_cutoff != 0 or self.teno_cutoff_kind != TenoCutoff.SHARP or self.teno_steepness != 4
                or self.adaptive_cutoff)

    def _check(self, family: str) -> None:
        """Checks the options against the family (``"weno"``, ``"teno"`` or ``"ao"``), as
        :cpp:func:`declib::ExtrusionScheme::create`."""
        cu6 = family == "weno" and self.weights == WenoWeights.CENTRAL_UPWIND
        cwenoz = family == "ao" and self.adaptive == AdaptiveOrderScheme.CENTRAL_WENO_Z
        if family == "teno":
            if self.order not in (5, 6, 8):
                raise ValueError("TENO has orders 5, 6 and 8")
        elif family == "ao":
            if self.order != 5:
                raise ValueError("the adaptive-order family has order 5")
        else:
            if self.order not in (3, 5, 6, 7):
                raise ValueError("the WENO family has orders 3, 5, 6 and 7")
            if (self.order == 6) != cu6:
                raise ValueError("order 6 of the WENO family is WENO-CU6 (WenoWeights.CENTRAL_UPWIND), "
                                 "which has order 6 only")
        if family != "weno" and self.weights not in (WenoWeights.Z, WenoWeights.JIANG_SHU):
            raise ValueError("TENO and the adaptive-order family have their own weights; leave weights at its "
                             "default")
        if self.z_power != 2 and not (family == "weno" and self.weights == WenoWeights.Z) and not cwenoz:
            raise ValueError("z_power applies to WenoWeights.Z and AdaptiveOrderScheme.CENTRAL_WENO_Z only")
        if (self.gamma_constant != 0 or self.gamma_power != 0) and family != "teno" and not cu6:
            raise ValueError("gamma_constant and gamma_power apply to TENO and WENO-CU6 only")
        if family != "teno" and self._teno_options():
            raise ValueError("the TENO cutoff options apply to Reconstruction.TENO only")
        if family != "ao" and self.adaptive != AdaptiveOrderScheme.WENO_AO:
            raise ValueError("adaptive applies to Reconstruction.ADAPTIVE_ORDER only")
        if self.linear_weight_high != 0 and family != "ao":
            raise ValueError("linear_weight_high applies to Reconstruction.ADAPTIVE_ORDER only")
        if self.linear_weight_low != 0 and not (
                family == "ao" and self.adaptive in (AdaptiveOrderScheme.WENO_AO, AdaptiveOrderScheme.CENTRAL_WENO_Z)):
            raise ValueError("linear_weight_low applies to AdaptiveOrderScheme.WENO_AO and CENTRAL_WENO_Z only")

    def _name(self, family: str, stencil: "ExtrusionStencil | None" = None) -> str:
        """The reconstruction part of :attr:`ExtrusionScheme.name`."""
        if family == "teno":
            s = f"teno{self.order}"
        elif family == "ao":
            s = {AdaptiveOrderScheme.WENO_AO: "weno-ao5", AdaptiveOrderScheme.CENTRAL_WENO_Z: "cweno-z5"}[self.adaptive]
        else:
            s = f"weno{self.order}-" + self.weights.value.replace("_", "-")
        if self.z_power != 2:
            s += f"-p{self.z_power:g}"
        if self.zplus_lambda != 0:
            s += f"-lambda{self.zplus_lambda:g}"
        if family == "teno":
            if self.teno_cutoff_kind == TenoCutoff.SMOOTH:
                s += "-smooth"
            if self.teno_steepness != 4:
                s += f"-s{self.teno_steepness:g}"
            if self.adaptive_cutoff:
                s += "-adaptive"
            if self.teno_cutoff != 0:
                s += f"-ct{self.teno_cutoff:g}"
        if self.linear_weight_high != 0:
            s += f"-hi{self.linear_weight_high:g}"
        if self.linear_weight_low != 0:
            s += f"-lo{self.linear_weight_low:g}"
        if self.monotonicity_preserving:
            s += "-mp"
        if self.mp_alpha != 4:
            s += f"-alpha{self.mp_alpha:g}"
        s += self._bvd_name()
        if self.gamma_constant != 0:
            s += f"-c{self.gamma_constant:g}"
        if self.gamma_power != 0:
            s += f"-q{self.gamma_power:g}"
        # The epsilon appears where it differs from the rule's automatic choice, as in C++.
        r = _FAMILY_RECONSTRUCTION[family]
        got = self.resolved_epsilon_scale(r, stencil)
        want = self._automatic_epsilon_scale(r, stencil)
        if got == EpsilonScale.FIXED and (want != EpsilonScale.FIXED or self.fixed_epsilon != 1e-40):
            s += f"-eps{self.fixed_epsilon:g}"
        if got == EpsilonScale.DOMAIN_MEAN and want == EpsilonScale.FIXED:
            s += "-dm"
        return s

    def _spec(self, family: str) -> str:
        """The reconstruction spec string of the binding."""
        if family == "teno":
            s = f"teno:{self.order}"
        elif family == "ao":
            s = f"ao:{self.adaptive.value}"
        else:
            s = f"weno:{self.order}:{self.weights.value}"
        if self.z_power != 2:
            s += f":p={self.z_power!r}"
        if self.zplus_lambda != 0:
            s += f":lambda={self.zplus_lambda!r}"
        if self.gamma_constant != 0:
            s += f":c={self.gamma_constant!r}"
        if self.gamma_power != 0:
            s += f":q={self.gamma_power!r}"
        if self.teno_cutoff != 0:
            s += f":ct={self.teno_cutoff!r}"
        if self.teno_cutoff_kind == TenoCutoff.SMOOTH:
            s += ":smooth"
        if self.teno_steepness != 4:
            s += f":s={self.teno_steepness!r}"
        if self.adaptive_cutoff:
            s += ":adaptive"
        if self.linear_weight_high != 0:
            s += f":hi={self.linear_weight_high!r}"
        if self.linear_weight_low != 0:
            s += f":lo={self.linear_weight_low!r}"
        if self.monotonicity_preserving:
            s += ":mp"
        if self.mp_alpha != 4:
            s += f":alpha={self.mp_alpha!r}"
        s += self._bvd_spec()
        if self.epsilon_scale == EpsilonScale.FIXED:
            s += f":eps={self.fixed_epsilon!r}"
        elif self.epsilon_scale == EpsilonScale.DOMAIN_MEAN:
            s += ":dm"
        return s

    def _bvd_name(self) -> str:
        return ("-bvd" if self.bvd else "") + (f"-beta{self.thinc_beta:g}" if self.thinc_beta != 1.6 else "")

    def _bvd_spec(self) -> str:
        return (":bvd" if self.bvd else "") + (f":beta={self.thinc_beta!r}" if self.thinc_beta != 1.6 else "")

    def __repr__(self) -> str:
        return (f"ReconstructionOptions(order={self.order}, weights={self.weights}, z_power={self.z_power}, "
                f"zplus_lambda={self.zplus_lambda}, epsilon_scale={self.epsilon_scale}, "
                f"fixed_epsilon={self.fixed_epsilon}, gamma_constant={self.gamma_constant}, "
                f"gamma_power={self.gamma_power}, teno_cutoff={self.teno_cutoff}, "
                f"teno_cutoff_kind={self.teno_cutoff_kind}, teno_steepness={self.teno_steepness}, "
                f"adaptive_cutoff={self.adaptive_cutoff}, bvd={self.bvd}, thinc_beta={self.thinc_beta})")


class ExtrusionStencil(enum.Enum):
    """The cells an extrusion reconstruction reads. Mirror of :cpp:enum:`declib::ExtrusionStencil`."""

    PENCIL = "pencil"
    """One-dimensional rows of cells along each swept direction (dimension splitting)."""
    BLOCK = "block"
    """Multi-dimensional blocks of cells, with least-squares polynomials of degree 2 and 4 on :math:`3^n`
    and :math:`5^n` cells and multi-resolution WENO weights (Zhu and Shu 2018). Face bounds, mixing ratios
    and smooth switches act as on pencils; no dual-hosted forms on grids with walls or irregular layouts.
    The WENO family of order 3 or 5 with Z weights and TENO of order 5 apply the scale-invariant Z rule or
    the TENO cutoff to the nested candidates (also to the candidates of the directional and sector
    stencils)."""
    DIRECTIONAL = "directional"
    """Blocks with the directional WENO candidates of Dumbser and Käser (central and one-sided blocks,
    weights :math:`\\lambda_s / (\\sigma_s + \\epsilon)^4`) for WENO3 and WENO5."""
    SECTOR = "sector"
    """Directional blocks with the :math:`2^n` sector (corner) blocks shifted along every axis in place
    of the :math:`2n` axis-shifted ones (as the finite-volume TENO of Ji, Fu et al., arXiv:2105.02127)."""


class IndicatorSpace(enum.Enum):
    """The densities the nonlinear parts of a reconstruction read on a mapped geometry.

    Mirror of :cpp:enum:`declib::IndicatorSpace`. The face values are always reconstructed from the
    reference densities; with :attr:`PHYSICAL` the smoothness indicators, the epsilon scale, the TENO
    cutoff and the adaptive-order and block indicators read the physical densities (reference density
    times :math:`|C|_{ref} / |C|_{phys}`), with an epsilon floor of :math:`(10^{-10}\\max|\\rho|)^2` over
    the stencil, so a uniform state (rounding-noise indicators) gets the linear weights. Limiter decisions (limited, MP5, PPM, the MP clip) always
    read the reference densities. No effect on rectilinear geometries."""

    AUTO = "auto"
    """Physical on vertex grids (polynomial coordinates of degree 1), reference on every other geometry."""
    REFERENCE = "reference"
    """The reference densities the reconstruction reads."""
    PHYSICAL = "physical"
    """The physical densities."""


class UpwindSwitch(enum.Enum):
    """How upwind-biased reconstructions blend the two sides. Mirror of :cpp:enum:`declib::UpwindSwitch`."""

    SIGN = "sign"
    """The upwind side only, picked by the sign of the velocity. Discontinuous at :math:`u = 0`."""
    TANH = "tanh"
    """:math:`\\theta(u) = (1 + \\tanh(u / \\delta)) / 2`. Smooth."""
    ALGEBRAIC = "algebraic"
    """:math:`\\theta(u) = (1 + u / \\sqrt{u^2 + \\delta^2}) / 2`. Smooth, with algebraic tails."""


class FaceBound(enum.Enum):
    """A bound the limited face values keep. Mirror of :cpp:enum:`declib::FaceBound`."""

    NONE = "none"
    """No limiter."""
    POSITIVE = "positive"
    """:math:`0 \\le \\hat a_f \\le \\kappa\\, a_u`: the face value blended with the upwind density
    :math:`a_u`, so that forward Euler keeps densities nonnegative under
    :math:`\\kappa\\, \\Delta t \\sum_{\\text{out}} u_f^+ |f| \\le |c|`. Every reconstruction but the centered one."""
    MONOTONE = "monotone"
    """:math:`\\hat a_f` between 0 and :math:`\\kappa\\, a_u`, for either sign of :math:`a_u`: the local bounds of a
    0-form in :math:`L_X f = i_X df`. A forward Euler step keeps the value at each vertex in the range of the
    vertex and its neighbours under :math:`\\kappa\\, \\Delta t \\sum_b |u^b| / h_b \\le 1`. Clips smooth extrema."""
    SMOOTH_EXTREMA = "monotone-smooth"
    """:attr:`MONOTONE`, widened by ``ratio_relaxation`` times the second difference of the 0-form at the extrema
    that the grid resolves and nowhere else: full order on smooth data, the strict bounds at fronts. For 1-forms in
    :class:`InteriorProduct` and 0-forms in :class:`LieDerivative` only. Needs a stencil width of 2."""


class RatioBounds(enum.Enum):
    """Bounds of the ratio of a mixing-ratio reconstruction. Mirror of :cpp:enum:`declib::RatioBounds`."""

    LOCAL = "local"
    """Smallest and largest ratio of the cell and its neighbours (:class:`RatioNeighbourhood`)."""
    GLOBAL = "global"
    """The bounds given with the carrier (``lower``, ``upper``)."""
    RELAXED = "relaxed"
    """The local bounds widened by ``ratio_relaxation`` times the largest second difference of the
    ratio nearby, within the global bounds."""
    SMOOTH_EXTREMA = "smooth"
    """The local bounds, widened by ``ratio_relaxation`` times the second difference of the ratio at the
    extrema that the grid resolves and nowhere else, within the global bounds: full order on smooth
    data, the strict local bounds at fronts. Needs a stencil width of 3."""


class RatioNeighbourhood(enum.Enum):
    """The cells whose ratios bound that of a cell in every :class:`RatioBounds` but
    :attr:`RatioBounds.GLOBAL`. The bounds hold for each choice under the same time step; a larger
    one clips less. Mirror of :cpp:enum:`declib::RatioNeighbourhood`."""

    AXIS = "axis"
    """The cell and its two neighbours along the reconstruction axis."""
    STAR = "star"
    """The cell and the cells that share a face with it."""
    BLOCK = "block"
    """The cell and the cells that share a vertex with it."""


# The reconstruction families and their names in ReconstructionOptions.
_FAMILIES = {Reconstruction.WENO: "weno", Reconstruction.TENO: "teno", Reconstruction.ADAPTIVE_ORDER: "ao"}
_LIMITED = (Reconstruction.LIMITED, Reconstruction.MP5, Reconstruction.PPM)
_FAMILY_RECONSTRUCTION = {v: k for k, v in _FAMILIES.items()}


class ExtrusionScheme:
    """The extrusion interior product of Mullen, Memari, de Goes and Desbrun.

    Mirror of :cpp:class:`declib::ExtrusionScheme`. Only the centered
    reconstruction is bilinear. The topology needs a ``stencil_width`` of
    at least :attr:`stencil_width`.

    Parameters
    ----------
    reconstruction : Reconstruction
        Face reconstruction of the form.
    weno_epsilon : float
        Coefficient of the WENO :math:`\\epsilon`, relative to the mean squared
        difference of neighbouring densities. See
        :cpp:member:`declib::ExtrusionOptions::weno_epsilon`.
    velocity_order : int
        Order of the centered velocity interpolation: 2, 4 or 6. Above 2 the
        product of velocity and density is averaged to fourth order, and with
        6 on pencil stencils without a face bound to sixth order
        (:cpp:member:`declib::ExtrusionOptions::velocity_order`).
    upwind_switch : UpwindSwitch
        How the upwind and WENO reconstructions blend the reconstructions
        from either side of a face with the velocity :math:`u` there:
        :math:`\\theta(u)` times the one from the left plus
        :math:`1 - \\theta(u)` times the one from the right. See
        :cpp:member:`declib::ExtrusionOptions::upwind_switch`.
    switch_width : float
        Velocity scale :math:`\\delta` of a smooth switch (positive).
    bound : FaceBound
        Limiter of the face values (every reconstruction but the centered one) and of the product correction
        of the velocity orders above 2. See
        :cpp:enum:`declib::FaceBound`.
    bound_kappa : float
        :math:`\\kappa \\ge 1` of a :class:`FaceBound`.
    ratio_bounds : RatioBounds
        Bounds of a mixing-ratio reconstruction (with a ``carrier`` or ``volume`` only). See
        :cpp:enum:`declib::RatioBounds`.
    ratio_band : float
        :math:`c > 0`: how far an exported ratio may lie from its upwind cell's.
    ratio_relaxation : float
        Factor of the second differences in :attr:`RatioBounds.RELAXED`,
        :attr:`RatioBounds.SMOOTH_EXTREMA` (there at least ``1 / (3 ratio_band)``, or smooth extrema are clipped)
        and :attr:`FaceBound.SMOOTH_EXTREMA` (at least ``1 / (2 bound_kappa)``).
    stencil : ExtrusionStencil
        The cells the reconstruction reads. See
        :cpp:member:`declib::ExtrusionOptions::stencil`.
    indicators : IndicatorSpace
        The densities the indicators read on mapped geometries. See
        :cpp:member:`declib::ExtrusionOptions::indicators`.
    recon : ReconstructionOptions, optional
        Order and parameters of :attr:`Reconstruction.WENO`, :attr:`Reconstruction.TENO` and
        :attr:`Reconstruction.ADAPTIVE_ORDER`, and the limiter of :attr:`Reconstruction.LIMITED` and
        :attr:`Reconstruction.MP5` (ignored by the other reconstructions). Defaults to order 5 with Z
        weights and :attr:`EpsilonScale.AUTO`.
    centered_order : int
        Order of :attr:`Reconstruction.CENTERED`: 2, 4 or 6 (above 2 pencil stencils only). See
        :cpp:member:`declib::ExtrusionOptions::centered_order`.
    geometric_carrier : bool
        On a mapped geometry, reconstruct the physical densities of scalar :math:`n`-forms (cell value over
        the cell integral of 1) and move them with the physical flux, so that a uniform density under a
        discretely divergence-free flux is steady to round-off for every rule. Changes nothing on
        rectilinear geometries or for lower degrees. See
        :cpp:member:`declib::ExtrusionOptions::geometric_carrier`.
    ratio_neighbourhood : RatioNeighbourhood
        The neighbours that the bounds (all but :attr:`RatioBounds.GLOBAL`) read. See
        :cpp:enum:`declib::RatioNeighbourhood`.
    """

    def __init__(self, reconstruction: Reconstruction = Reconstruction.CENTERED,
                 weno_epsilon: float = 1.0, velocity_order: int = 2,
                 upwind_switch: UpwindSwitch = UpwindSwitch.SIGN, switch_width: float = 0.0,
                 bound: FaceBound = FaceBound.NONE, bound_kappa: float = 2.0,
                 ratio_bounds: RatioBounds = RatioBounds.LOCAL, ratio_band: float = 1.0,
                 ratio_relaxation: float = 0.5, stencil: ExtrusionStencil = ExtrusionStencil.PENCIL,
                 recon: ReconstructionOptions | None = None, indicators: IndicatorSpace = IndicatorSpace.AUTO,
                 centered_order: int = 2, geometric_carrier: bool = False,
                 ratio_neighbourhood: RatioNeighbourhood = RatioNeighbourhood.STAR):
        if velocity_order not in (2, 4, 6):
            raise ValueError("velocity_order must be 2, 4 or 6")
        if centered_order not in (2, 4, 6):
            raise ValueError("centered_order must be 2, 4 or 6")
        if centered_order != 2 and reconstruction != Reconstruction.CENTERED:
            raise ValueError("centered_order applies to Reconstruction.CENTERED only")
        if centered_order != 2 and stencil != ExtrusionStencil.PENCIL:
            raise TypeError("centered reconstructions of order 4 and 6 run on pencil stencils only")
        if upwind_switch != UpwindSwitch.SIGN and not switch_width > 0:
            raise ValueError("a smooth upwind switch needs a positive switch_width")
        if bound != FaceBound.NONE and reconstruction == Reconstruction.CENTERED:
            raise TypeError("a face bound needs an upwind-biased reconstruction")
        if not bound_kappa >= 1:
            raise ValueError("bound_kappa must be at least 1")
        if not ratio_band > 0:
            raise ValueError("ratio_band must be positive")
        if not ratio_relaxation >= 0:
            raise ValueError("ratio_relaxation must not be negative")
        if recon is None:
            recon = ReconstructionOptions()
        if reconstruction in _FAMILIES:
            recon._check(_FAMILIES[reconstruction])
            if stencil != ExtrusionStencil.PENCIL:
                block_weno = (reconstruction == Reconstruction.WENO and recon.order in (3, 5)
                              and recon.weights in (WenoWeights.JIANG_SHU, WenoWeights.Z))
                block_teno = reconstruction == Reconstruction.TENO and recon.order == 5
                if not (block_weno or block_teno):
                    raise TypeError("on block stencils the families have WENO of order 3 or 5 with Jiang-Shu or Z "
                                    "weights, and TENO of order 5")
                if recon.monotonicity_preserving:
                    raise TypeError("the MP clip runs on pencil stencils only")
                if recon.adaptive_cutoff:
                    raise TypeError("the adaptive TENO cutoff runs on pencil stencils only")
        if recon.limiter != SlopeLimiter.MONOTONIZED_CENTRAL and reconstruction != Reconstruction.LIMITED:
            raise ValueError("limiter applies to Reconstruction.LIMITED only")
        if recon.monotonicity_preserving and reconstruction not in _FAMILIES:
            raise ValueError("monotonicity_preserving applies to the WENO, TENO and adaptive-order families")
        if recon.mp_alpha != 4 and not (reconstruction == Reconstruction.MP5 or (
                reconstruction in _FAMILIES and recon.monotonicity_preserving)):
            raise ValueError("mp_alpha applies to Reconstruction.MP5 and the MP clip only")
        if recon.bvd and reconstruction not in _FAMILIES and reconstruction not in _LIMITED:
            raise ValueError("bvd applies to the WENO, TENO and adaptive-order families and the limited "
                             "reconstructions")
        if recon.bvd and reconstruction in (Reconstruction.WENO, Reconstruction.TENO) and recon.order > 6:
            raise ValueError("bvd needs a rule that reads at most two cells upwind (WENO up to order 6, TENO "
                             "up to order 6)")
        if recon.bvd and stencil != ExtrusionStencil.PENCIL:
            raise TypeError("bvd runs on pencil stencils only")
        if (recon.bvd and reconstruction in _FAMILIES and recon.order >= 5 and not recon.monotonicity_preserving
                and recon.resolved_epsilon_scale(reconstruction, stencil) == EpsilonScale.DOMAIN_MEAN):
            raise ValueError("bvd after a rule of order 5 or 6 needs EpsilonScale.FIXED or the MP clip")
        block_limited = reconstruction == Reconstruction.LIMITED and stencil == ExtrusionStencil.BLOCK
        if reconstruction in _LIMITED and stencil != ExtrusionStencil.PENCIL and not block_limited:
            raise TypeError("MP5 and PPM run on pencil stencils, Reconstruction.LIMITED on pencils and blocks")
        if block_limited and recon.limiter != SlopeLimiter.MONOTONIZED_CENTRAL:
            raise ValueError("limiter applies to pencils; on blocks block_limiter chooses the limiter")
        if recon.block_limiter != BlockLimiter.BARTH_JESPERSEN and not block_limited:
            raise ValueError("block_limiter applies to Reconstruction.LIMITED on ExtrusionStencil.BLOCK only")
        self.stencil = stencil
        self.indicators = indicators
        self.geometric_carrier = bool(geometric_carrier)
        self.centered_order = centered_order
        self.reconstruction = reconstruction
        self.recon = recon
        self.weno_epsilon = weno_epsilon
        self.velocity_order = velocity_order
        self.upwind_switch = upwind_switch
        self.switch_width = switch_width
        self.bound = bound
        self.bound_kappa = bound_kappa
        self.ratio_bounds = ratio_bounds
        self.ratio_neighbourhood = RatioNeighbourhood(ratio_neighbourhood)
        self.ratio_band = ratio_band
        self.ratio_relaxation = ratio_relaxation

    @property
    def name(self) -> str:
        """``extrusion-<reconstruction>`` (``extrusion-centered4`` and ``-centered6`` for those orders,
        ``extrusion-weno<order>-<weights>`` for the WENO family,
        ``extrusion-teno<order>`` for TENO, ``extrusion-weno-ao5`` or ``-cweno-z5`` for the adaptive-order
        family, ``extrusion-limited-<limiter>`` (on blocks ``limited-barth-jespersen``), ``extrusion-mp5`` and
        ``extrusion-ppm``, with the suffixes of :cpp:func:`declib::ExtrusionScheme::name`),
        with ``-u4`` or ``-u6`` for a higher velocity order, ``-tanh`` or ``-algebraic`` for a smooth
        upwind switch (not for centered), ``-positive``, ``-monotone`` or ``-monotone-smooth`` for a
        :class:`FaceBound`, ``-ratio-global`` or ``-ratio-relaxed`` or ``-ratio-smooth`` for those
        ratio bounds, ``-ratio-axis`` or ``-ratio-block`` for those neighbourhoods,
        ``-block``, ``-directional`` or ``-sector`` for block stencils,
        ``-reference-indicators`` or ``-physical-indicators`` for an explicit :class:`IndicatorSpace` and
        ``-geometric`` for the geometric carrier."""
        suffix = "" if self.velocity_order == 2 else f"-u{self.velocity_order}"
        if self.reconstruction != Reconstruction.CENTERED and self.upwind_switch != UpwindSwitch.SIGN:
            suffix += "-" + self.upwind_switch.value
        if self.bound != FaceBound.NONE:
            suffix += "-" + self.bound.value
        if self.ratio_bounds != RatioBounds.LOCAL:
            suffix += "-ratio-" + self.ratio_bounds.value
        if self.ratio_neighbourhood != RatioNeighbourhood.STAR:
            suffix += "-ratio-" + self.ratio_neighbourhood.value
        if self.stencil != ExtrusionStencil.PENCIL:
            suffix += "-" + self.stencil.value
        if self.indicators != IndicatorSpace.AUTO:
            suffix += "-" + self.indicators.value + "-indicators"
        if self.geometric_carrier:
            suffix += "-geometric"
        return "extrusion-" + self._recon_name() + suffix

    def _recon_name(self) -> str:
        if self.reconstruction in _FAMILIES:
            return self.recon._name(_FAMILIES[self.reconstruction], self.stencil)
        if self.reconstruction == Reconstruction.LIMITED and self.stencil != ExtrusionStencil.PENCIL:
            return "limited-" + self.recon.block_limiter.value.replace("_", "-")
        if self.reconstruction == Reconstruction.LIMITED:
            s = "limited-" + self.recon.limiter.value.replace("_", "-")
        elif self.reconstruction == Reconstruction.MP5 and self.recon.mp_alpha != 4:
            s = f"mp5-alpha{self.recon.mp_alpha:g}"
        elif self.reconstruction == Reconstruction.CENTERED and self.centered_order != 2:
            s = f"centered{self.centered_order}"
        else:
            s = self.reconstruction.value
        return s + self.recon._bvd_name() if self.reconstruction in _LIMITED else s

    def _recon_spec(self) -> str:
        if self.reconstruction in _FAMILIES:
            return self.recon._spec(_FAMILIES[self.reconstruction])
        if self.reconstruction == Reconstruction.LIMITED and self.stencil != ExtrusionStencil.PENCIL:
            return "limited:" + self.recon.block_limiter.value
        if self.reconstruction == Reconstruction.LIMITED:
            s = "limited:" + self.recon.limiter.value
        elif self.reconstruction == Reconstruction.MP5 and self.recon.mp_alpha != 4:
            s = f"mp5:alpha={self.recon.mp_alpha!r}"
        elif self.reconstruction == Reconstruction.CENTERED and self.centered_order != 2:
            s = f"centered{self.centered_order}"
        else:
            s = self.reconstruction.value
        return s + self.recon._bvd_spec() if self.reconstruction in _LIMITED else s

    def _args(self) -> tuple:
        return (self._recon_spec(), self.weno_epsilon, self.velocity_order, self.upwind_switch.value,
                self.switch_width, self.bound.value, self.bound_kappa,
                self.ratio_bounds.value + "/" + self.ratio_neighbourhood.value, self.ratio_band,
                self.ratio_relaxation, self.stencil.value + "/" + self.indicators.value, self.geometric_carrier)

    @property
    def stencil_width(self) -> int:
        """Halo width the scheme reads."""
        recon = {"weno3": 2, "weno5": 3}.get(self.reconstruction.value, 1)
        if self.reconstruction == Reconstruction.CENTERED:
            recon = self.centered_order // 2
        if self.reconstruction == Reconstruction.WENO:
            recon = 3 if self.recon.order == 6 else (self.recon.order + 1) // 2
        if self.reconstruction == Reconstruction.TENO:
            recon = 4 if self.recon.order == 8 else 3
        if self.reconstruction == Reconstruction.ADAPTIVE_ORDER:
            recon = 3
        if self.reconstruction == Reconstruction.LIMITED:
            recon = 2
        if self.reconstruction in (Reconstruction.MP5, Reconstruction.PPM):
            recon = 3
        if self.reconstruction in _FAMILIES and self.recon.monotonicity_preserving:
            recon = max(recon, 3)
        if self.recon.bvd:
            recon = max(recon, 4)
        if self.stencil != ExtrusionStencil.PENCIL:
            # The block level: 2 for WENO5 and the order-5 families, 1 for WENO3 and order 3.
            order = self.recon.order if self.reconstruction in _FAMILIES else 0
            level = 2 if self.reconstruction == Reconstruction.WENO5 or order == 5 else \
                1 if self.reconstruction == Reconstruction.WENO3 or order == 3 else 0
            if self.stencil == ExtrusionStencil.BLOCK:
                recon = 3 if level == 2 else 2
            else:
                recon = {2: 5, 1: 3}.get(level, 2)
        if self.bound == FaceBound.SMOOTH_EXTREMA:
            recon = max(recon, 2)
        if self.ratio_bounds == RatioBounds.SMOOTH_EXTREMA:
            recon = max(recon, 3)
        velocity = self.velocity_order // 2 + (1 if self.velocity_order > 2 else 0)
        return max(recon, velocity)

    @property
    def is_bilinear(self) -> bool:
        """True for the centered reconstruction."""
        return self.reconstruction == Reconstruction.CENTERED

    @property
    def is_linear_in_form(self) -> bool:
        """Whether :math:`\\alpha \\mapsto i_X \\alpha` is linear for a fixed :math:`X`.

        True for centered and upwind. Not for upwind with a face bound above velocity order 2, whose product correction
        is clipped (a mixing ratio clips it too, which the scheme does not know).
        """
        if self.reconstruction == Reconstruction.UPWIND:
            return self.velocity_order == 2 or self.bound == FaceBound.NONE
        return self.reconstruction == Reconstruction.CENTERED

    @property
    def is_differentiable_in_form(self) -> bool:
        """Whether :math:`\\alpha \\mapsto i_X \\alpha` is differentiable with its derivative available.

        True for schemes linear in the form, and without a face bound for the WENO family, TENO with
        ``TenoCutoff.SMOOTH`` (not adaptive) and the adaptive-order family, all with the fixed epsilon (explicit
        or from :attr:`EpsilonScale.AUTO`) and
        without the MP clip or ``bvd``, on pencils and on the block stencils alike (the limited
        reconstructions, also with a block limiter, select branches). :meth:`InteriorProduct.derivative_in_form` is then the
        exact Jacobian in the form. See :cpp:func:`declib::ExtrusionScheme::is_differentiable_in_form`.
        """
        if self.is_linear_in_form:
            return True
        if self.bound != FaceBound.NONE:
            return False
        if self.reconstruction not in _FAMILIES:
            return False
        r = self.recon
        if (r.resolved_epsilon_scale(self.reconstruction, self.stencil) != EpsilonScale.FIXED
                or r.monotonicity_preserving or r.bvd):
            return False
        if self.reconstruction == Reconstruction.TENO:
            return r.teno_cutoff_kind == TenoCutoff.SMOOTH and not r.adaptive_cutoff
        return True


class VectorRepresentation(enum.Enum):
    """How the advecting field is held. Mirror of :cpp:enum:`declib::VectorRepresentation`."""

    FLUX = "flux"
    """A twisted scalar :math:`(n-1)`-form, the flux :math:`i_X \\mathrm{vol}`."""
    VECTOR = "vector"
    """A straight vector-valued 0-form of components."""


class InteriorProduct(BilinearOperator):
    """Interior product :math:`(X, \\alpha) \\mapsto i_X \\alpha`.

    Mirror of :cpp:class:`declib::InteriorProduct`. ``X`` is a twisted
    scalar :math:`(n-1)`-form (a flux) or a straight vector-valued 0-form.
    On a structured mapped geometry the extrusion runs on the reference grid,
    with the reference velocity :math:`J^{-1} X` (vector) or
    :math:`\\pm F / (|\\hat f| \\det J)` (flux).

    Parameters
    ----------
    vector_space : FormSpace
        Space holding the vector field.
    form_space : FormSpace
        Space of :math:`k`-forms, :math:`k \\ge 1`.
    scheme : ExtrusionScheme
        Discretization.
    carrier : Form, optional
        A density :math:`\\rho` in ``form_space`` for a mixing-ratio reconstruction
        (:cpp:struct:`declib::MixingRatio`): the face values are
        :math:`\\hat\\rho_f \\hat\\sigma_f` with :math:`\\hat\\sigma_f` the limited reconstruction of
        :math:`\\alpha / \\rho`. Twisted scalar :math:`n`-forms and upwind or WENO schemes only. Held by
        reference. On cells cut by walls the velocity has to be a flux, and the result is the limited flux through
        the faces inside; what passes the walls (:class:`~declib.limiters.WallFlux`) limits it but is not in it.
    lower, upper : float
        Global bounds of the ratio (with ``volume`` of the density).
    reference : Form, optional
        A reference (equilibrium) state :math:`\\alpha_{\\mathrm{ref}}` in ``form_space``
        (:cpp:struct:`declib::ReferenceState`): the reconstruction reads the deviation
        :math:`\\alpha - \\alpha_{\\mathrm{ref}}` and the reference adds its centered face values,
        :math:`i_X \\alpha = i_X^{\\mathrm{scheme}}(\\alpha - \\alpha_{\\mathrm{ref}}) + i_X^{\\mathrm{centered}}
        \\alpha_{\\mathrm{ref}}`. Every :math:`\\alpha_{\\mathrm{ref}} + c\\mu` (:math:`\\mu` of constant
        density) then gets the centered face values from either upwind side. The map is affine in
        :math:`\\alpha`: ``fix_left`` raises, :meth:`linearization` is its linear part and
        :meth:`linearization_lift` the rest. Extrusion schemes; with a face bound (forms of any degree) the
        limiter bounds the total face value and blends toward the balanced low-order value :math:`r_f + w_u`,
        clamped into the interval of the bound, :math:`[0, \\kappa a_u]` for densities (the hydrostatic
        reconstruction with :math:`\\alpha_{\\mathrm{ref}} = -b`), see
        :cpp:struct:`declib::ReferenceState`. With a ``carrier`` it must be a ratio reference
        (``reference_carrier`` set). Held by reference.
    reference_carrier : Form, optional
        :math:`\\rho_{\\mathrm{ref}}` of a ratio reference (needs ``carrier``; twisted scalar
        :math:`n`-forms): the reference is the ratio
        :math:`\\sigma_{\\mathrm{ref}} = \\alpha_{\\mathrm{ref}} / \\rho_{\\mathrm{ref}}`, and
        :math:`i_X \\alpha = \\sigma_{\\mathrm{ref},f}\\, i_X \\rho + i_X(\\alpha - \\sigma_{\\mathrm{ref}} \\rho)`
        face by face, so every :math:`(\\sigma_{\\mathrm{ref}} + c)\\rho` is transported as
        :math:`\\sigma_{\\mathrm{ref},f} + c` times the carrier's flux. The face ratio is the quotient of
        the centered face densities, or ``reference_face_values``. A finite ``lower`` or ``upper`` limits
        the ratio itself with the scheme's :class:`RatioBounds` (upwind-biased schemes), the
        clip starting from the balanced ratio :math:`\\sigma_{\\mathrm{ref},f} + \\sigma_u -
        \\sigma_{\\mathrm{ref},u}` where admissible; with both infinite the ratio is not limited, and a
        face bound is refused. Held by reference.
    reference_face_values : Form, optional
        Supplied face values (:cpp:enumerator:`declib::ReferenceFace::Supplied`), :math:`n`-forms
        only: a form in the range space whose value on each face is the reference face density
        :math:`r_f` (offset reference) or face ratio :math:`\\sigma_{\\mathrm{ref},f}` (ratio reference)
        itself, for example the secant ratio a discrete equilibrium asks for. In cells cut by walls they
        are the values of the faces inside the domain. Held by reference.
    reference_face_order : int
        Order of the centered reference face values (without ``reference_face_values``): 2, 4 or 6, see
        :cpp:member:`declib::ReferenceState::face_order`. The topology needs a ``stencil_width`` of at
        least half of it.
    reference_single_pass : bool
        Apply an offset reference on scalar :math:`n`-forms in one pass of the kernel (the default;
        :cpp:member:`declib::ReferenceState::single_pass`), or as two interior products (``False``, for
        comparisons). The two agree to round-off.
    volume : bool
        The volume form as the carrier (:cpp:func:`declib::MixingRatio::volume`), instead of a
        ``carrier``: the ratio is the density of the form itself, which the scheme's
        :class:`RatioBounds` then keep in the range of its neighbours. With a ``reference`` (and no
        ``reference_carrier``) the deviation from it is reconstructed and the whole density bounded.
    """

    def __init__(self, vector_space: FormSpace, form_space: FormSpace, scheme: ExtrusionScheme,
                 carrier: Form | None = None, lower: float = -math.inf, upper: float = math.inf,
                 reference: Form | None = None, reference_carrier: Form | None = None,
                 reference_face_values: Form | None = None, reference_face_order: int = 2,
                 reference_single_pass: bool = True, volume: bool = False):
        self.left, self.right, self.scheme = vector_space, form_space, scheme
        self._carrier = carrier
        self.volume = bool(volume)
        self.reference = reference
        self.reference_carrier = reference_carrier
        self.reference_face_values = reference_face_values
        self.reference_face_order = reference_face_order
        self._impl = _core.InteriorProduct(vector_space._impl, form_space._impl, *scheme._args(),
                                           carrier._impl if carrier is not None else None, lower, upper,
                                           reference._impl if reference is not None else None,
                                           reference_carrier._impl if reference_carrier is not None else None,
                                           reference_face_values._impl if reference_face_values is not None
                                           else None, reference_face_order, reference_single_pass, bool(volume))
        t = form_space.type
        self.range = form_space.manifold.space(t.degree - 1, t.orientation, t.bundle)

    @property
    def representation(self) -> VectorRepresentation:
        """How the vector field is held, from the type of ``vector_space``.

        See :cpp:func:`declib::representation_of`.
        """
        return VectorRepresentation(_core.interior_representation(self._impl))

    def linearization(self, X: Form, alpha: Form) -> LinearOperator:
        """:math:`\\beta \\mapsto i_X \\beta` with the reconstruction frozen at ``(X, alpha)``.

        Equals ``fix_left(X)`` for the centered scheme. With a ``reference`` it is the linear part of
        the affine map (the weights frozen at the deviation). See
        :cpp:func:`declib::InteriorProduct::linearization`.
        """
        return _Wrapped(self.right, self.range, self._impl.linearization(X._impl, alpha._impl))

    def derivative_in_form(self, X: Form, alpha: Form) -> LinearOperator:
        """The derivative :math:`\\beta \\mapsto \\partial_\\alpha (i_X \\alpha)\\, \\beta` at ``(X, alpha)``.

        The weights of :meth:`linearization` plus the derivative of the weights (forward-mode
        differentiation of the reconstruction, on block stencils of the weights in the indicators, the
        epsilon held fixed): the exact Jacobian in the form when :attr:`has_exact_jacobian_right`, the
        derivative of the active branch for the piecewise-smooth rules (also the block limiters, face bounds
        and mixing ratios, with a ``carrier`` or ``volume``). Raises ``TypeError`` for bounded ratio
        references and face bounds with a reference on block stencils of a grid with walls. With a reference
        it is the derivative at the deviation. Follows later changes to
        ``X`` and ``alpha``. See :cpp:func:`declib::InteriorProduct::derivative_in_form`.
        """
        return _Wrapped(self.right, self.range, self._impl.derivative_in_form(X._impl, alpha._impl))

    def frozen_extrusion(self, s, omega, a, b, part: str = "value", carrier=None):
        """The frozen extrusion :math:`E(s, \\omega; w, \\beta)` as a node of expression graphs.

        :math:`E` extrudes :math:`\\beta` by the velocity :math:`w` with the upwind side read from
        :math:`s` and the reconstruction weights from :math:`\\omega`, so that
        :math:`i_X \\alpha = E(X, \\alpha; X, \\alpha)` (without data) and :meth:`linearization` is
        :math:`\\beta \\mapsto E(X, \\alpha; X, \\beta)`. ``part`` selects the node:

        - ``"value"``: :math:`E(s, \\omega; w, \\beta)` in ``range``, with ``(a, b) = (w, beta)``;
        - ``"transpose_in_velocity"``: the transpose in :math:`w` applied to a covector :math:`y` of the
          range, in the vector space, with ``(a, b) = (beta, y)``;
        - ``"transpose_in_form"``: the transpose in :math:`\\beta`, in the form space, with
          ``(a, b) = (w, y)``.

        ``s``, ``omega``, ``a`` and ``b`` are :class:`~declib.composed.Expr` nodes. The node is differentiable in
        all four inputs (the side and the weights as
        :cpp:func:`declib::InteriorProduct::frozen_extrusion` describes). With a mixing ratio (``carrier``
        given to the constructor) the node takes the carrier as a fifth input, ``carrier`` (an
        :class:`~declib.composed.Expr`), and is differentiable in it too; with ``volume`` it has four
        inputs. Raises ``TypeError`` with a ``reference``, or when ``carrier`` is given without a stored
        carrier or missing with one.
        """
        from declib.composed import Expr

        spaces = {
            "value": self.range,
            "transpose_in_velocity": self.left,
            "transpose_in_form": self.right,
        }
        if part not in spaces:
            raise TypeError(f"frozen_extrusion: unknown part {part!r}")
        c = carrier._impl if carrier is not None else None
        impl = self._impl.frozen_extrusion(part, s._impl, omega._impl, a._impl, b._impl, c)
        refs = (self,) + s._refs + omega._refs + a._refs + b._refs + (carrier._refs if carrier is not None else ())
        return Expr._make(impl, spaces[part], refs)

    def with_carrier(self, X, alpha, carrier):
        r""":math:`i_X \alpha` with a mixing ratio whose carrier :math:`\rho` is an input of the graph.

        The node :math:`E(X, \alpha; X, \alpha; \rho)` of :meth:`frozen_extrusion`: the interior product
        itself holds its ``carrier`` and has no derivative in it; this node is differentiable in
        :math:`\rho` too (the derivative of the active branch). Its value reads no exterior values of
        ``alpha`` in the place of :math:`\beta`. ``X``, ``alpha`` and ``carrier`` are
        :class:`~declib.composed.Expr` nodes. Raises ``TypeError`` without a stored ``carrier`` or with a
        ``reference``. See :cpp:func:`declib::InteriorProduct::with_carrier`.
        """
        from declib.composed import Expr

        impl = self._impl.with_carrier(X._impl, alpha._impl, carrier._impl)
        return Expr._make(impl, self.range, (self,) + X._refs + alpha._refs + carrier._refs)

    @property
    def has_exact_jacobian_left(self) -> bool:
        """Whether the derivative in the vector field is exact.

        True for bilinear schemes, and for smooth upwind switches without a face bound or limited ratio
        (``carrier``, ``volume``): ``piecewise_jacobian_left`` then holds the derivative of the switch at
        every target of the product correction. Not on block stencils of a grid with a non-periodic axis. See :cpp:func:`declib::InteriorProduct::has_exact_jacobian_left`.
        """
        return self._impl.has_exact_jacobian_left()

    @property
    def has_exact_jacobian_right(self) -> bool:
        """Whether the derivative in the form is exact.

        True for a scheme differentiable in the form, and for the smooth rules with an
        epsilon scaled by the domain mean (through its chain rule); false with a mixing ratio (other than that
        of an unbounded ratio reference) or a limiter that reads the reference.

        See :cpp:func:`declib::InteriorProduct::has_exact_jacobian_right`.
        """
        return self._impl.has_exact_jacobian_right()

    @property
    def has_dense_jacobian_right(self) -> bool:
        """Whether the exact derivative in the form couples every degree of freedom.

        True when it carries the chain rule through an epsilon scaled by the domain mean (a rank-K term):
        assembled, it is a dense matrix, so the approximate linearization of a graph keeps the frozen
        weights for this product. See :cpp:func:`declib::InteriorProduct::has_dense_jacobian_right`.
        """
        return self._impl.has_dense_jacobian_right()

    def linearization_lift(self, X: Form, alpha: Form) -> Form:
        """``apply(X, alpha)`` minus ``linearization(X, alpha)`` applied to ``alpha``: the constant part.

        With a ``reference`` it holds the reference's face values minus their frozen reconstruction, plus
        the contribution of exterior values. See :cpp:func:`declib::InteriorProduct::linearization_lift`.
        """
        return Form._from_impl(self.range, self._impl.linearization_lift(X._impl, alpha._impl))

    def adjoint(self) -> BilinearOperator:
        """The pairing adjoint :math:`i_X^\\dagger` (bilinear schemes only).

        :math:`\\langle i_X \\alpha, \\beta \\rangle = \\langle \\alpha, i_X^\\dagger \\beta \\rangle`
        to round-off. See :cpp:class:`declib::InteriorProductAdjoint`.
        """
        adj = BilinearOperator.__new__(BilinearOperator)
        adj._impl = self._impl.adjoint()
        adj.left, adj.right, adj.range = self.left, self.range.dual_space(), self.right.dual_space()
        return adj


class NonlinearOperator:
    """A differentiable nonlinear map :math:`F : V \\to W` between forms or multi-forms.

    Mirror of :cpp:class:`declib::NonlinearOperator`. Subclass it and
    implement :meth:`apply` and :meth:`jacobian` on forms, or build one from
    functions on forms or on multi-forms with :meth:`from_functions`.
    """

    domain: FormSpace
    """Space of inputs."""
    range: FormSpace
    """Space of outputs."""

    def apply(self, x: Form, y: Form) -> None:
        """Compute :math:`y = F(x)`."""
        raise NotImplementedError

    def jacobian(self, x: Form) -> LinearOperator:
        """The linearization :math:`DF(x)`."""
        raise NotImplementedError

    @property
    def has_exact_jacobian(self) -> bool:
        """Whether :meth:`jacobian` is the exact derivative (default ``True``).

        See :cpp:func:`declib::NonlinearOperator::has_exact_jacobian`.
        """
        return True

    def approximate_jacobian(self, x: Form) -> LinearOperator:
        """A cheaper linearization at ``x``, for preconditioning; defaults to :meth:`jacobian`.

        See :cpp:func:`declib::NonlinearOperator::approximate_jacobian`.
        """
        return self.jacobian(x)

    @property
    def has_piecewise_jacobian(self) -> bool:
        """Whether :meth:`piecewise_jacobian` is available: the exact Jacobian, or the derivative of the active branch.

        Defaults to :attr:`has_exact_jacobian`. See :cpp:func:`declib::NonlinearOperator::has_piecewise_jacobian`.
        """
        impl = getattr(self, "_impl", None)
        if impl is not None and hasattr(impl, "has_piecewise_jacobian"):
            return impl.has_piecewise_jacobian()
        return self.has_exact_jacobian

    @property
    def has_dense_jacobian(self) -> bool:
        """Whether :meth:`jacobian` couples every degree of freedom, so that it is dense once assembled.

        True for an exact Jacobian through a domain-wide quantity (the domain-mean epsilon of the WENO
        weights); ``"auto"`` Jacobians in :class:`~declib.solvers.NonlinearProblem` then apply it matrix-free. Defaults to
        ``False``. See :cpp:func:`declib::NonlinearOperator::has_dense_jacobian`.
        """
        impl = getattr(self, "_impl", None)
        if impl is not None and hasattr(impl, "has_dense_jacobian"):
            return impl.has_dense_jacobian()
        return False

    def piecewise_jacobian(self, x: Form) -> LinearOperator:
        """The exact Jacobian where there is one, else the derivative of the active branch (``kind="piecewise"``).

        Raises ``TypeError`` when :attr:`has_piecewise_jacobian` is false. See
        :cpp:func:`declib::NonlinearOperator::piecewise_jacobian`.
        """
        impl = getattr(self, "_impl", None)
        if impl is not None and hasattr(impl, "piecewise_jacobian"):
            return _Wrapped(self.domain, self.range, impl.piecewise_jacobian(x._impl))
        if not self.has_exact_jacobian:
            raise TypeError(f"{type(self).__name__}: no exact Jacobian and no derivative of the active branch")
        return self.jacobian(x)

    def differentiability(self, order: int = 1):
        """The :class:`~declib.composed.DerivativeQuality` of the derivatives of order ``order``.

        Order 1 from :attr:`has_exact_jacobian`, :attr:`has_piecewise_jacobian` and
        :attr:`has_approximate_jacobian`; higher orders exact for linear and affine operators, else none.
        See :cpp:func:`declib::NonlinearOperator::differentiability`.
        """
        from declib.composed import DerivativeQuality, Structure

        impl = getattr(self, "_impl", None)
        if impl is not None and hasattr(impl, "differentiability"):
            return DerivativeQuality(impl.differentiability(order))
        if order <= 0:
            return DerivativeQuality.EXACT
        if order == 1:
            if self.has_exact_jacobian:
                return DerivativeQuality.EXACT
            if self.has_piecewise_jacobian:
                return DerivativeQuality.PIECEWISE
            return DerivativeQuality.APPROXIMATE if self.has_approximate_jacobian else DerivativeQuality.NONE
        if self.structure in (Structure.LINEAR, Structure.AFFINE, Structure.CONSTANT):
            return DerivativeQuality.EXACT
        if order == 2 and self.has_second_derivative:
            first = self.differentiability(1)
            return DerivativeQuality.EXACT if first == DerivativeQuality.EXACT else DerivativeQuality.PIECEWISE
        return DerivativeQuality.NONE

    @property
    def has_second_derivative(self) -> bool:
        """Whether :meth:`apply_second_derivative` and :meth:`apply_second_derivative_transpose` are available.

        Default: true when a subclass implements :meth:`apply_second_derivative`, or for linear,
        affine and constant structures (whose second derivative is zero). See
        :cpp:func:`declib::NonlinearOperator::has_second_derivative`.
        """
        from declib.composed import Structure

        impl = getattr(self, "_impl", None)
        if impl is not None and hasattr(impl, "has_second_derivative"):
            return impl.has_second_derivative()
        if type(self).apply_second_derivative is not NonlinearOperator.apply_second_derivative:
            return True
        return self.structure in (Structure.LINEAR, Structure.AFFINE, Structure.CONSTANT)

    def apply_second_derivative(self, x: Form, v1: Form, v2: Form, y: Form) -> None:
        """The second derivative :math:`y = D^2 F(x)[v_1, v_2]`, symmetric in :math:`v_1` and :math:`v_2`.

        Exact where the Jacobian is, of the active branch otherwise. A Python subclass implements
        it together with :meth:`apply_second_derivative_transpose` to be twice differentiable in
        composed operators. Raises ``TypeError`` when :attr:`has_second_derivative` is false. See
        :cpp:func:`declib::NonlinearOperator::apply_second_derivative`.
        """
        impl = getattr(self, "_impl", None)
        if impl is not None and hasattr(impl, "apply_second_derivative"):
            impl.apply_second_derivative(x._impl, v1._impl, v2._impl, y._impl)
            return
        self._zero_second_derivative(y, "apply_second_derivative")

    def apply_second_derivative_transpose(self, x: Form, v: Form, w: Form, z: Form) -> None:
        """The second-order adjoint product :math:`z = (D^2 F(x)[v])^T w`.

        ``w`` is in ``range`` and ``z`` in ``domain``, with
        :math:`\\langle z, u \\rangle = \\langle w, D^2 F(x)[v, u] \\rangle` for every ``u``. See
        :cpp:func:`declib::NonlinearOperator::apply_second_derivative_transpose`.
        """
        impl = getattr(self, "_impl", None)
        if impl is not None and hasattr(impl, "apply_second_derivative_transpose"):
            impl.apply_second_derivative_transpose(x._impl, v._impl, w._impl, z._impl)
            return
        self._zero_second_derivative(z, "apply_second_derivative_transpose")

    def _zero_second_derivative(self, y: Form, what: str) -> None:
        from declib.composed import Structure

        if self.structure not in (Structure.LINEAR, Structure.AFFINE, Structure.CONSTANT):
            raise TypeError(f"{getattr(self, 'name', type(self).__name__)}: {what}: no second derivative")
        y.fill(0.0)

    def check_second_derivative(self, x: Form, v: Form, u: Form, w: Form, h0: float = 1e-2, n: int = 6,
                                kind=None) -> tuple[list[float], float]:
        """Taylor test and symmetry test of :meth:`apply_second_derivative_transpose` at ``x``.

        Returns ``(remainders, symmetry)`` as :func:`declib.composed.check_second_derivative`: the
        remainders fall by about 4 per halving of ``h``, the symmetry is round-off. ``kind`` is
        ``EXACT`` (default) or ``PIECEWISE``. See :cpp:func:`declib::check_second_derivative`.
        """
        from declib.composed import Linearization

        kind = Linearization.EXACT if kind is None else Linearization(kind)
        impl = getattr(self, "_impl", None)
        if not isinstance(impl, _core.NonlinearOperator):
            impl = _core.NonlinearOperator.from_python(self, self.domain._impl, self.range._impl)
        if self._multi_args(x) if hasattr(self, "_multi_args") else False:
            r, sym = impl.check_second_derivative_multi(x._impl, v._impl, u._impl, w._impl, h0, n, kind.value)
        else:
            r, sym = impl.check_second_derivative(x._impl, v._impl, u._impl, w._impl, h0, n, kind.value)
        return list(r), sym

    @property
    def has_approximate_jacobian(self) -> bool:
        """Whether :meth:`approximate_jacobian` is available (default ``True``).

        See :cpp:func:`declib::NonlinearOperator::has_approximate_jacobian`.
        """
        return True

    @property
    def structure(self):
        """The declared :class:`~declib.composed.Structure` (default ``NONLINEAR``).

        See :cpp:func:`declib::NonlinearOperator::structure`.
        """
        from declib.composed import Structure

        return Structure.NONLINEAR

    @staticmethod
    def from_functions(domain: FormSpace | MultiFormSpace, range: FormSpace | MultiFormSpace, apply,
                       jacobian=None, approximate=None, structure=None,
                       name: str = "NonlinearOperator") -> NonlinearOperator:
        """An operator given by functions, on forms or on multi-forms.

        See :cpp:func:`declib::NonlinearOperator::from_functions`. The
        functions are called back from C++ with forms or multi-forms that
        borrow the solver's vectors: keep no reference to them.

        Parameters
        ----------
        domain, range : FormSpace or MultiFormSpace
            Spaces of the inputs and outputs, both form spaces or both
            multi-form spaces.
        apply : callable
            ``apply(x, y)`` writes :math:`F(x)` into ``y``.
        jacobian : callable, optional
            ``jacobian(x)`` returns the derivative :math:`DF(x)`, a
            :class:`LinearOperator` on forms or a :class:`MultiOperator` on
            multi-forms, holding ``x`` by reference.
        approximate : callable, optional
            A cheaper linearization with the same signature; solvers
            assemble it to precondition Jacobian-free Newton–Krylov. Without
            either, the solver runs Jacobian-free Newton–Krylov with no
            preconditioner matrix.
        structure : Structure, optional
            The declared structure (default ``NONLINEAR``);
            ``LINEAR`` or ``AFFINE`` lets a
            :class:`~declib.solvers.LinearProblem` take the operator (it
            then needs ``jacobian``).
        name : str
            Name used in error messages.
        """
        from declib.composed import Structure

        structure = Structure.NONLINEAR if structure is None else Structure(structure)
        return _CoreNonlinear._from_functions(domain, range, apply, jacobian, approximate, structure, name)

    @staticmethod
    def from_composed(G) -> NonlinearOperator:
        """A :class:`~declib.composed.ComposedOperator` as an operator on the multi-forms of its arguments and outputs.

        See :cpp:func:`declib::NonlinearOperator::from_composed`.
        """
        out = _CoreNonlinear(G.domain_space, G.range_space, _core.NonlinearOperator.from_composed(G._impl))
        out._refs = {"composed": G}
        return out

    def apply_jacobian(self, x: Form, v: Form, y: Form) -> None:
        """The Jacobian-vector product :math:`y = DF(x)\\, v`.

        See :cpp:func:`declib::NonlinearOperator::apply_jacobian`.
        """
        self.jacobian(x).apply(v, y)

    def apply_jacobian_transpose(self, x: Form, w: Form, z: Form) -> None:
        """The vector-Jacobian product :math:`z = DF(x)^T w`, for reverse-mode differentiation.

        ``w`` is in ``range`` and ``z`` in ``domain``. The default applies
        the transpose of :meth:`jacobian`; override it when a cheaper product
        exists. See :cpp:func:`declib::NonlinearOperator::apply_jacobian_transpose`.
        """
        self.jacobian(x).apply_transpose(w, z)

    def check_jacobian(self, x: Form, v: Form, h0: float = 1e-2, n: int = 6) -> list[float]:
        """Taylor remainders :math:`|F(x + h v) - F(x) - h\\, DF(x) v|_\\infty` for :math:`h = h_0 2^{-i}`, :math:`i < n`.

        They fall by about 4 per halving when the Jacobian is exact. See
        :cpp:func:`declib::NonlinearOperator::check_jacobian`.
        """
        f0 = self(x)
        jv = self.range.zeros()
        self.apply_jacobian(x, v, jv)
        out, h = [], h0
        for _ in range(n):
            xp = x.copy()
            xp.axpy(h, v)
            fp = self(xp)
            fp.axpy(-1.0, f0)
            fp.axpy(-h, jv)
            out.append(fp.norm("max"))
            h /= 2
        return out

    def __call__(self, x: Form) -> Form:
        """Apply to a form, or build an expression node when ``x`` is an :class:`~declib.composed.Expr`."""
        if not isinstance(x, Form):
            return x._apply_nonlinear(self)
        y = self.range.zeros()
        self.apply(x, y)
        return y



class _CoreNonlinear(NonlinearOperator):
    """A NonlinearOperator with a C++ handle: one from :meth:`NonlinearOperator.from_functions` or ``from_composed``."""

    def __init__(self, domain, range, impl):
        self._multi = isinstance(domain, MultiFormSpace)
        if self._multi:
            self.domains, self.ranges = domain, range
            single = len(domain) == 1 and len(range) == 1
            self.domain = domain.components[0] if single else None
            self.range = range.components[0] if single else None
        else:
            self.domain, self.range = domain, range
        self._impl = impl
        # The latest linearization of each kind, which the solvers hold.
        self._refs = {}

    @classmethod
    def _from_functions(cls, domain, range, apply, jacobian, approximate, structure, name):
        from declib.forms import MultiForm

        multi = isinstance(domain, MultiFormSpace)
        if multi != isinstance(range, MultiFormSpace):
            raise TypeError("NonlinearOperator.from_functions: domain and range must both be form spaces or both "
                            "multi-form spaces")
        out = cls.__new__(cls)
        refs = {}

        if multi:
            def wrap_in(impl):
                return MultiForm._from_impl(domain, impl)

            def wrap_out(impl):
                return MultiForm._from_impl(range, impl)
        else:
            def wrap_in(impl):
                return Form._from_impl(domain, impl)

            def wrap_out(impl):
                return Form._from_impl(range, impl)

        def call_apply(x_impl, y_impl):
            apply(wrap_in(x_impl), wrap_out(y_impl))

        def linearization(f, kind):
            if f is None:
                return None

            def call(x_impl):
                J = f(wrap_in(x_impl))
                refs[kind] = J
                if multi and isinstance(J, MultiOperator):
                    return J._impl
                return J

            return call

        make = _core.NonlinearOperator.from_multi_functions if multi else _core.NonlinearOperator.from_functions
        impl = make(domain._impl, range._impl, call_apply, linearization(jacobian, "exact"),
                    linearization(approximate, "approximate"), structure.value, name)
        out.__init__(domain, range, impl)
        out._refs = refs
        return out

    @property
    def name(self) -> str:
        return self._impl.name()

    @property
    def has_exact_jacobian(self) -> bool:
        return self._impl.has_exact_jacobian()

    @property
    def has_approximate_jacobian(self) -> bool:
        return self._impl.has_approximate_jacobian()

    @property
    def structure(self):
        from declib.composed import Structure

        return Structure(self._impl.structure())

    def _multi_args(self, x) -> bool:
        from declib.forms import MultiForm

        return isinstance(x, MultiForm)

    def apply(self, x, y) -> None:
        """:math:`y = F(x)` on forms or on multi-forms."""
        if self._multi_args(x):
            self._impl.apply_multi(x._impl, y._impl)
        else:
            self._impl.apply(x._impl, y._impl)

    def __call__(self, x):
        """:math:`F(x)` as a new form or multi-form, or an expression node for an :class:`~declib.composed.Expr`."""
        if self._multi_args(x):
            y = self.ranges.zeros()
            self.apply(x, y)
            return y
        return super().__call__(x)

    def jacobian(self, x):
        """The linearization :math:`DF(x)` (held by reference): a :class:`MultiOperator` for a multi-form ``x``."""
        if self._multi_args(x):
            return MultiOperator._from_impl(self.domains, self.ranges, self._impl.jacobian_multi(x._impl, "exact"))
        return _Wrapped(self.domain, self.range, self._impl.jacobian(x._impl))

    def approximate_jacobian(self, x):
        """The cheaper linearization at ``x`` (held by reference)."""
        if self._multi_args(x):
            return MultiOperator._from_impl(self.domains, self.ranges,
                                            self._impl.jacobian_multi(x._impl, "approximate"))
        return _Wrapped(self.domain, self.range, self._impl.approximate_jacobian(x._impl))

    def apply_jacobian(self, x, v, y) -> None:
        """:math:`y = DF(x)\\, v`."""
        if self._multi_args(x):
            self._impl.apply_jacobian_multi(x._impl, v._impl, y._impl)
        else:
            self._impl.apply_jacobian(x._impl, v._impl, y._impl)

    def apply_jacobian_transpose(self, x, w, z) -> None:
        """:math:`z = DF(x)^T w`."""
        if self._multi_args(x):
            self._impl.apply_jacobian_transpose_multi(x._impl, w._impl, z._impl)
        else:
            self._impl.apply_jacobian_transpose(x._impl, w._impl, z._impl)

    def apply_second_derivative(self, x, v1, v2, y) -> None:
        """:math:`y = D^2 F(x)[v_1, v_2]` on forms or on multi-forms."""
        if self._multi_args(x):
            self._impl.apply_second_derivative_multi(x._impl, v1._impl, v2._impl, y._impl)
        else:
            self._impl.apply_second_derivative(x._impl, v1._impl, v2._impl, y._impl)

    def apply_second_derivative_transpose(self, x, v, w, z) -> None:
        """:math:`z = (D^2 F(x)[v])^T w` on forms or on multi-forms."""
        if self._multi_args(x):
            self._impl.apply_second_derivative_transpose_multi(x._impl, v._impl, w._impl, z._impl)
        else:
            self._impl.apply_second_derivative_transpose(x._impl, v._impl, w._impl, z._impl)

    def check_jacobian(self, x, v, h0: float = 1e-2, n: int = 6, kind=None) -> list[float]:
        """Taylor remainders; on multi-forms, ``kind`` (a :class:`~declib.composed.Linearization`) picks the linearization."""
        if self._multi_args(x):
            from declib.composed import Linearization

            kind = Linearization.EXACT if kind is None else Linearization(kind)
            return list(self._impl.check_jacobian_multi(x._impl, v._impl, h0, n, kind.value))
        return list(self._impl.check_jacobian(x._impl, v._impl, h0, n))


class TriskWeights(enum.Enum):
    """Weights of :class:`TriskR` and :class:`TriskW`. Mirror of :cpp:enum:`declib::TriskWeights`.

    Both read the kites, the intersections of a primal 2-cell and a dual
    2-cell.
    """

    COMBINATORIAL = "combinatorial"
    """Every kite counts as 1 (``R = 1/4`` on interior cells); the products with ``1`` of :class:`WhitneyCup`."""
    METRIC = "metric"
    """Kite areas, ``R = |c ∩ c~| / |c~|`` (the default)."""


class PhiScheme(enum.Enum):
    """The TRiSK kinetic energy: weights of :class:`TriskPhi` and the Hollingsworth-stable variants.

    Mirror of :cpp:enum:`declib::PhiScheme`. ``COMBINATORIAL``, ``METRIC``
    and ``BLENDED`` are weights of Phi; ``HOLLINGSWORTH`` and ``CUSTOM`` sum
    energies of mapped velocities, ``sum_k w_k K(A_k u)``, with the
    combinatorial Phi (only :class:`KineticEnergy`, :class:`MassFlux` and
    :class:`MassFluxRatio` accept them).
    """

    COMBINATORIAL = "combinatorial"
    """Weight 1/2 per twisted cell next to an edge (the :class:`AdjointCup` product), the default."""
    METRIC = "metric"
    """The share of the diamond of each edge inside each twisted cell, from the kite areas."""
    BLENDED = "blended"
    """Gassmann's blend ``alpha K_cell + (1 - alpha) R^ K_vertex`` (``blend`` = alpha, 3/4 by default)."""
    HOLLINGSWORTH = "hollingsworth"
    """``(1 - beta) K(u) + beta K(u_bar)``, ``u_bar`` the average of the parallel edges one row away across the flow.

    ``beta`` is ``cross_weight``: 1/4 by default (stable with the
    energy-conserving :class:`TriskQ`), 1/3 for the weights of HKRB.
    """
    CUSTOM = "custom"
    """``sum_k w_k K(A_k u)`` for user ``terms``, with the combinatorial Phi."""


def _phi_terms(terms):
    """The ``(weight, operator handle or None)`` list of the C++ extension."""
    if terms is None:
        return None
    return [(float(w), A._impl if A is not None else None) for w, A in terms]


class TriskR(LinearOperator):
    """TRiSK ``R``: twisted 2-forms to straight 2-forms.

    Mirror of :cpp:class:`declib::TriskR`. Each twisted 2-cell spreads its
    value over the straight 2-cells it overlaps, with weights
    ``|c ∩ c~| / |c~|`` (:attr:`TriskWeights.METRIC`) or one over their
    number (:attr:`TriskWeights.COMBINATORIAL`). Columns sum to 1, so mass
    is kept. Two-dimensional structured grids, either grid mapping,
    periodic or bounded, rectilinear or mapped.

    Parameters
    ----------
    domain : FormSpace
        Scalar twisted 2-forms.
    weights : TriskWeights, default TriskWeights.METRIC
        The weights.
    """

    def __init__(self, domain: FormSpace, weights: TriskWeights = TriskWeights.METRIC):
        self.domain = domain
        self.range = domain.manifold.space(2, Orientation.STRAIGHT)
        self.weights = weights
        self._impl = _core.TriskR(domain._impl, weights.value)


class TriskW(LinearOperator):
    """TRiSK ``W``: twisted 1-forms (fluxes) to straight 1-forms, derived from ``R``.

    Mirror of :cpp:class:`declib::TriskW`. The unique operator on the TRiSK
    stencil with potential vorticity compatibility, ``d_S W F = R d_T F`` on
    every straight 2-cell (half and quarter cells at walls included), and
    antisymmetry in the topological pairing, ``<W F, G> = -<W G, F>``. With
    ``GridMapping.twisted_on_primal`` the wall edges carry no flux and W
    ignores those columns, except on open faces: their wall edges carry flux
    and W reads them like interior edges (see :class:`TriskWallClosure` for
    the rest of the open-boundary closure). With
    ``GridMapping.straight_on_primal`` the open faces carry the boundary
    fluxes as natural data of the flux (one slot per boundary vertex and
    face), which the action reads on the wall edges (see
    :class:`TriskOpenBoundary`); assembled matrices hold the interior
    weights.

    Parameters
    ----------
    domain : FormSpace
        Scalar twisted 1-forms.
    weights : TriskWeights, default TriskWeights.METRIC
        The weights of the ``R`` it is derived from.
    open : list of declib.forms.BoundaryRegion, optional
        The open faces.
    """

    def __init__(self, domain: FormSpace, weights: TriskWeights = TriskWeights.METRIC,
                 open: list[BoundaryRegion] | None = None):
        self.domain = domain
        self.range = domain.manifold.space(1, Orientation.STRAIGHT)
        self.weights = weights
        self.open = list(open or [])
        self._impl = _core.TriskW(domain._impl, weights.value, [r._impl for r in self.open])


class TriskHalfCellFlux(LinearOperator):
    """The outflow of the half twisted cells at a boundary, through the edges on the lines inward.

    Mirror of :cpp:class:`declib::TriskHalfCellFlux`, for
    ``GridMapping.straight_on_primal``: ``N``, twisted 2-forms to twisted
    1-forms. ``W`` and ``Q`` give the edge normal to a boundary that leaves a
    half cell half of what a uniform flow along the boundary needs.
    ``P† Q P`` with ``P = 1 + N d`` (:meth:`correction`) extrapolates the
    value there from the next two edges. It is exact for that flow, does no
    work and has the vorticity balance of ``Q``; ``P F = F`` where the
    boundary cells have no divergence. A uniform ``q`` stays uniform but for
    the four cells next to the boundary in a flow that converges there.

    Parameters
    ----------
    domain : FormSpace
        Scalar twisted 2-forms on a 2D structured grid with
        ``GridMapping.straight_on_primal`` and at least three cells along
        every axis with boundaries.
    """

    def __init__(self, domain: FormSpace):
        self.domain = domain
        self.range = domain.manifold.space(1, Orientation.TWISTED)
        self._impl = _core.TriskHalfCellFlux(domain._impl)

    @staticmethod
    def correction(fluxes: FormSpace) -> LinearOperator:
        """``P = 1 + N d`` on the twisted 1-forms ``fluxes``; ``pairing_adjoint()`` gives ``P†``.

        Mirror of :cpp:func:`declib::TriskHalfCellFlux::correction`. ``d``
        reads the slot fluxes of open faces (natural data); the result has
        no natural data.
        """
        return _Wrapped(fluxes, fluxes, _core.TriskHalfCellFlux_correction(fluxes._impl))


class WeightedMass(BilinearOperator):
    """The mass matrix of a Hodge star with a weight at every vertex.

    Mirror of :cpp:class:`declib::WeightedMass`:
    ``W(w, a) = M[w] a = sum_v w_v M_v a`` for a 0-form ``w`` and a k-form
    ``a`` on the primal complex, with symmetric positive semidefinite
    ``M_v`` that add up to the star's mass matrix. So ``W(1, a) = M a``, and
    the transpose in the weight, ``transpose_left(W)(a, b)_v = a^T M_v b``,
    is a density at the vertices that sums to ``a^T M b`` and is nonnegative
    for ``a = b``.

    Parameters
    ----------
    space : FormSpace
        Scalar-valued forms hosted on the primal complex.
    scheme : HodgeScheme or HodgeOptions, default HodgeScheme.DIAGONAL
        The star. ``HodgeScheme.HIGH_ORDER`` raises ``TypeError``, as does a
        star whose matrix is no sum of squares of the kind needed (see the
        user guide).
    material : declib.material.Material, optional
        Material coefficient inside the star.
    """

    def __init__(self, space: FormSpace, scheme: HodgeScheme | HodgeOptions = HodgeScheme.DIAGONAL,
                 material: Material | None = None):
        self.left = space.manifold.space(0, space.type.orientation)
        self.right = space
        self.range = space
        self.scheme = scheme
        self.material = material
        self._impl = _core.WeightedMass(space._impl, _hodge(scheme), material._impl if material else None)


class TriskPhi(BilinearOperator):
    """The TRiSK kinetic energy product of a straight and a twisted 1-form, a twisted 2-form.

    Mirror of :cpp:class:`declib::TriskPhi`:
    ``Phi(u, y)_c = sum_e phi_{c,e} s_e u_e y_e`` with ``s_e`` the signs of
    the topological pairing. The weights of each edge sum to 1, so
    ``sum_c Phi(u, y)_c = <u, y>``.

    Parameters
    ----------
    left : FormSpace
        Scalar straight 1-forms.
    scheme : PhiScheme, default PhiScheme.COMBINATORIAL
        The weights: ``COMBINATORIAL``, ``METRIC`` or ``BLENDED``
        (``HOLLINGSWORTH`` and ``CUSTOM`` raise ``TypeError``).
    blend : float, default 0.75
        ``alpha`` of ``PhiScheme.BLENDED``, in [0, 1].
    """

    def __init__(self, left: FormSpace, scheme: PhiScheme = PhiScheme.COMBINATORIAL, blend: float = 0.75):
        self.left = left
        self.right = left.manifold.space(1, Orientation.TWISTED)
        self.range = left.manifold.space(2, Orientation.TWISTED)
        self.scheme = scheme
        self._impl = _core.TriskPhi(left._impl, scheme.value, blend)


class KineticEnergy(NonlinearOperator):
    """The TRiSK kinetic energy ``K = Phi(u, star u) / 2``, a twisted 2-form, of a straight 1-form ``u``.

    Mirror of :cpp:class:`declib::KineticEnergy`. With the diagonal star
    ``K >= 0`` cell by cell and ``sum K = <u, star u> / 2`` (not for
    ``PhiScheme.HOLLINGSWORTH``, whose energy norm smooths across the flow);
    the Jacobian is exact. ``HOLLINGSWORTH`` and ``CUSTOM`` give
    ``K = sum_k w_k K_0(A_k u)``.

    Parameters
    ----------
    domain : FormSpace
        Scalar straight 1-forms.
    scheme : PhiScheme, default PhiScheme.COMBINATORIAL
        The kinetic energy.
    star : LinearOperator, optional
        A Hodge star from ``domain`` to the twisted 1-forms; the diagonal
        :class:`HodgeStar` by default (``HOLLINGSWORTH`` needs a diagonal one).
    blend : float, default 0.75
        ``alpha`` of ``PhiScheme.BLENDED``, in [0, 1].
    terms : list of tuple, optional
        The terms ``(w_k, A_k)`` of ``PhiScheme.CUSTOM``: a float weight
        ``>= 0`` and a :class:`LinearOperator` from ``domain`` to ``domain``
        (None is the identity).
    cross_weight : float, default 0.25
        ``beta`` of ``PhiScheme.HOLLINGSWORTH``, in [0, 1].
    """

    def __init__(self, domain: FormSpace, scheme: PhiScheme = PhiScheme.COMBINATORIAL,
                 star: LinearOperator | None = None, blend: float = 0.75,
                 terms: list[tuple[float, LinearOperator | None]] | None = None, cross_weight: float = 0.25):
        self.domain = domain
        self.range = domain.manifold.space(2, Orientation.TWISTED)
        self.scheme = scheme
        self._star = star
        self._terms = terms
        self._impl = _core.KineticEnergy(domain._impl, scheme.value, star._impl if star is not None else None,
                                         blend, _phi_terms(terms), cross_weight)

    def apply(self, x: Form, y: Form) -> None:
        """Compute ``y = K(x)``."""
        self._impl.apply(x._impl, y._impl)

    def jacobian(self, x: Form) -> LinearOperator:
        """The exact Jacobian at ``x``; follows later changes of ``x``."""
        return _Wrapped(self.domain, self.range, self._impl.jacobian(x._impl))

    def apply_jacobian(self, x: Form, v: Form, y: Form) -> None:
        """``y = DK(x) v``."""
        self._impl.apply_jacobian(x._impl, v._impl, y._impl)

    def apply_jacobian_transpose(self, x: Form, w: Form, z: Form) -> None:
        """``z = DK(x)^T w``, matrix-free."""
        self._impl.apply_jacobian_transpose(x._impl, w._impl, z._impl)


class MassFlux(BilinearOperator):
    """The TRiSK mass flux ``F = (h_e star u + S star^T S (h_e u)) / 2``, a twisted 1-form.

    Mirror of :cpp:class:`declib::MassFlux`. Bilinear in the mass ``h``
    (twisted 2-form, the first argument) and the velocity ``u`` (straight
    1-form). ``h_e`` is the edge depth of Phi (:meth:`edge_depth`) and
    ``S`` the pairing signs, so that ``F`` is the derivative in ``u`` of
    ``sum_c (h_c / |c|) K(u)_c``: the shallow water energy is conserved
    exactly for every Hodge star. For ``PhiScheme.HOLLINGSWORTH`` and
    ``PhiScheme.CUSTOM``, ``F = sum_k w_k A_k^dagger F_0(h, A_k u)``, still
    the derivative of the kinetic energy.

    Parameters
    ----------
    velocity : FormSpace
        Scalar straight 1-forms.
    scheme : PhiScheme, default PhiScheme.COMBINATORIAL
        The kinetic energy.
    star : LinearOperator, optional
        As for :class:`KineticEnergy`.
    blend : float, default 0.75
        As for :class:`KineticEnergy`.
    terms : list of tuple, optional
        As for :class:`KineticEnergy`.
    cross_weight : float, default 0.25
        As for :class:`KineticEnergy`.
    """

    def __init__(self, velocity: FormSpace, scheme: PhiScheme = PhiScheme.COMBINATORIAL,
                 star: LinearOperator | None = None, blend: float = 0.75,
                 terms: list[tuple[float, LinearOperator | None]] | None = None, cross_weight: float = 0.25):
        self.left = velocity.manifold.space(2, Orientation.TWISTED)
        self.right = velocity
        self.range = velocity.manifold.space(1, Orientation.TWISTED)
        self.scheme = scheme
        self._star = star
        self._terms = terms
        self._impl = _core.MassFlux(velocity._impl, scheme.value, star._impl if star is not None else None, blend,
                                    _phi_terms(terms), cross_weight)

    def edge_depth(self, h: Form) -> Form:
        """The edge depth ``h_e = sum_c phi_{c,e} h_c / |c|``, in the layout of the twisted 1-forms."""
        he = self.range.zeros()
        _core.mass_flux_edge_depth(self._impl, h._impl, he._impl)
        return he


class EdgeBound(enum.Enum):
    """The bound that the edge values of :class:`TriskQ` and :class:`MassFluxRatio` keep.

    Mirror of :cpp:enum:`declib::EdgeBound`.
    """

    NONE = "none"
    """No limiter."""
    POSITIVE = "positive"
    """Between 0 and ``kappa`` times the upwind value: nonnegative values stay nonnegative."""
    LOCAL = "local"
    """Within the local bounds of the two cells, a local minimum and maximum principle."""


@dataclasses.dataclass(frozen=True)
class EdgeBoundOptions:
    """The bound of the edge values of a TRiSK operator, with its parameters.

    Mirror of :cpp:struct:`declib::EdgeBoundOptions`, which has the bounds and the time steps they hold
    under. An operator also takes a bare :class:`EdgeBound`, with the defaults for the rest.

    Parameters
    ----------
    bound : EdgeBound, default EdgeBound.LOCAL
        The bound.
    kappa : float, default 2
        The largest ratio of an edge value to its upwind value, for :attr:`EdgeBound.POSITIVE`.
    ratio_bounds : RatioBounds, default RatioBounds.LOCAL
        Which bounds a cell has, for :attr:`EdgeBound.LOCAL`. ``RatioBounds.LOCAL`` needs a stencil width of
        2, ``RELAXED`` and ``SMOOTH_EXTREMA`` one of 3.
    neighbourhood : RatioNeighbourhood, default RatioNeighbourhood.STAR
        The neighbours whose values bound that of a cell.
    band : float, default 1
        How far an edge value may lie from its upwind cell's, relative to that cell's distance to its bounds.
    relaxation : float, default 0.5
        The factor of the second differences in ``RatioBounds.RELAXED`` and ``RatioBounds.SMOOTH_EXTREMA``.
    lower, upper : float, optional
        Global bounds on top of the local ones (:class:`MassFluxRatio` takes at least 0 for ``lower``).
    """

    bound: EdgeBound = EdgeBound.LOCAL
    kappa: float = 2.0
    ratio_bounds: RatioBounds = RatioBounds.LOCAL
    neighbourhood: RatioNeighbourhood = RatioNeighbourhood.STAR
    band: float = 1.0
    relaxation: float = 0.5
    lower: float = -math.inf
    upper: float = math.inf


def _edge_bound(bound: EdgeBound | EdgeBoundOptions) -> tuple:
    o = EdgeBoundOptions(bound) if isinstance(bound, EdgeBound) else bound
    return (o.bound.value, o.kappa, o.ratio_bounds.value, o.neighbourhood.value, o.band, o.relaxation, o.lower,
            o.upper)


class QScheme(enum.Enum):
    """Coefficients of the TRiSK PV flux :class:`TriskQ`. Mirror of :cpp:enum:`declib::QScheme`."""

    ENERGY_CONSERVING = "energy-conserving"
    """``Q_ee' = W_ee' (q_e + q_e') / 2``, antisymmetric for every ``q`` (the default)."""
    ACCURATE = "accurate"
    """``Q_ee' = q_e W_ee'``, not antisymmetric."""


class QWallRule(enum.Enum):
    """The pairs of wall edges of :class:`TriskQ` with ``GridMapping.straight_on_primal``.

    Mirror of :cpp:enum:`declib::QWallRule`. Pairs of a wall edge and an
    interior edge use the interior edge value under every rule but
    :attr:`PLAIN`.
    """

    BOUNDARY_DATA = "boundary-data"
    """The mean of the boundary data of ``q`` on the two edges (the default); total circulation exact when they are constant on each wall loop."""
    LOOP_MEAN = "loop-mean"
    """The mean of the edge values over the wall loop; total circulation exact for any data."""
    PLAIN = "plain"
    """No wall rule; total circulation not conserved."""


class QEdgeReconstruction(enum.Enum):
    """How :class:`TriskQ` gets the edge values of ``q``. Mirror of :cpp:enum:`declib::QEdgeReconstruction`."""

    CENTERED = "centered"
    """The mean at the two ends of the twisted edge across ``e`` (the default).

    With ``centered_order`` 4 and 6 the weights are ``(-1, 7, 7, -1) / 12`` and ``(1, -8, 37, 37, -8, 1) / 60``
    along the line through the ends; the order drops by two where the line leaves the domain.
    """
    APVM = "apvm"
    """Anticipated potential vorticity, ``q_e - tau (u . grad q)_e`` with ``tau = c |e| / |u|``."""
    WENO = "weno"
    """Jiang-Shu WENO (order 3 or 5) across the edge, upwinded by the TRiSK velocity (:class:`QWenoUpwind`)."""


class QWenoUpwind(enum.Enum):
    """How the WENO edge values weigh their two one-sided values. Mirror of :cpp:enum:`declib::QWenoUpwind`."""

    SIGN = "sign"
    """The value of the upwind side, by the sign of the velocity ``v`` across the edge (the default)."""
    SMOOTH = "smooth"
    """The weights ``(1 +- v / sqrt(v^2 + w^2)) / 2``, with ``w`` the velocity along the edge.

    Continuous in the velocity: upwind for a flow across the edge, the mean of both sides for a flow along it.
    """


class TriskQ(BilinearOperator):
    """The TRiSK PV flux ``Q(q) F``, a straight 1-form, of the potential vorticity and a flux.

    Mirror of :cpp:class:`declib::TriskQ`.
    ``(Q(q) F)_e = sum_e' W_ee' c_ee' F_e'`` on the stencil of :class:`TriskW`,
    with the coefficients of :class:`QScheme` from the edge values of
    :class:`QEdgeReconstruction` and the wall rule of :class:`QWallRule`.
    ``q = 1`` (with boundary data 1) gives ``Q = W``.
    :attr:`QScheme.ENERGY_CONSERVING` is antisymmetric in the pairing for
    every ``q``; with walls and ``GridMapping.straight_on_primal`` the total
    circulation is exact under :attr:`QWallRule.BOUNDARY_DATA` (constant
    boundary data on each wall loop) and :attr:`QWallRule.LOOP_MEAN`.

    Parameters
    ----------
    fluxes : FormSpace
        Scalar twisted 1-forms on a 2D structured grid.
    scheme : QScheme, default QScheme.ENERGY_CONSERVING
        The coefficients.
    wall_rule : QWallRule, default QWallRule.BOUNDARY_DATA
        The rule for pairs of wall edges.
    edge : QEdgeReconstruction, default QEdgeReconstruction.CENTERED
        The edge values of ``q``.
    weights : TriskWeights, default TriskWeights.METRIC
        The weights of the ``W`` that ``Q`` is built on.
    velocity : Form, optional
        The velocity (straight 1-form) read by APVM and WENO, held by
        reference: updating it updates ``Q``.
    star : LinearOperator, optional
        The Hodge star in the TRiSK velocity; the diagonal :class:`HodgeStar` by default.
    apvm_c : float, default 0.5
        The constant of the APVM time scale.
    weno_order : int, default 5
        3 or 5.
    weno_epsilon : float, default 1e-6
        The epsilon of the WENO smoothness weights.
    weno_upwind : QWenoUpwind, default QWenoUpwind.SIGN
        The weights of the two one-sided WENO values.
    centered_order : int, default 2
        2, 4 or 6, the order of the centered edge values. Orders 4 and 6
        need a topology stencil width of 2 and 3.
    open : list of declib.forms.BoundaryRegion, optional
        The open faces: ``Q`` is built on the :class:`TriskW` with these
        faces. With ``GridMapping.straight_on_primal`` the action reads the
        slot fluxes with the boundary data of ``q`` at the midpoint of each
        wall edge as the coefficient (see :class:`TriskOpenBoundary`).
    bound : EdgeBound or EdgeBoundOptions, default EdgeBound.NONE
        The bound of the edge values. With :attr:`EdgeBound.LOCAL`, :attr:`QScheme.ACCURATE` and a mass moved by the
        same flux ``q`` stays in its local bounds (with walls and ``GridMapping.straight_on_primal`` under
        :attr:`QWallRule.PLAIN`); with :attr:`QScheme.ENERGY_CONSERVING` it only damps.
    flux : Form, optional
        The flux whose signs ``(W F)_e`` tell the upwind sides of ``bound``, held by reference: usually the form
        ``Q`` is applied to. Needed with a bound; :meth:`node` takes them from its input instead.
    weno_weights : WenoWeights, default WenoWeights.JIANG_SHU
        The WENO weights, ``JIANG_SHU`` or ``Z``.
    depth_ratio : float, default 0
        The cap of the coefficients by the depth, for thin layers in rotation: no pair of edges accelerates the
        fluid by more than ``depth_ratio`` times the absolute vorticity times the velocity at the other edge. It
        changes nothing where the depths around the two edges vary by less than this factor, and ``Q`` stays
        antisymmetric. At least 1 (2 to 4 is a good choice), or 0 for no cap; needs
        :attr:`QScheme.ENERGY_CONSERVING`.
    mass : Form, optional
        The mass (twisted 2-form) of that cap, the one in the denominator of ``q``, held by reference. Needed with a
        cap; :meth:`node` takes it as an input instead.
    """

    def __init__(self, fluxes: FormSpace, scheme: QScheme = QScheme.ENERGY_CONSERVING,
                 wall_rule: QWallRule = QWallRule.BOUNDARY_DATA,
                 edge: QEdgeReconstruction = QEdgeReconstruction.CENTERED,
                 weights: TriskWeights = TriskWeights.METRIC, velocity: Form | None = None,
                 star: LinearOperator | None = None, apvm_c: float = 0.5, weno_order: int = 5,
                 weno_epsilon: float = 1e-6, open: list[BoundaryRegion] | None = None,
                 weno_upwind: QWenoUpwind = QWenoUpwind.SIGN, centered_order: int = 2,
                 bound: EdgeBound | EdgeBoundOptions = EdgeBound.NONE, flux: Form | None = None,
                 weno_weights: WenoWeights = WenoWeights.JIANG_SHU, depth_ratio: float = 0.0,
                 mass: Form | None = None):
        self.left = fluxes.manifold.space(0, Orientation.TWISTED)
        self.right = fluxes
        self.range = fluxes.manifold.space(1, Orientation.STRAIGHT)
        self.scheme = scheme
        self.wall_rule = wall_rule
        self.edge = edge
        self.weno_upwind = weno_upwind
        self.bound = bound
        self._velocity = velocity
        self._flux = flux
        self.depth_ratio = depth_ratio
        self._mass = mass
        self._star = star
        self._impl = _core.TriskQ(fluxes._impl, scheme.value, wall_rule.value, edge.value, weights.value,
                                  velocity._impl if velocity is not None else None,
                                  star._impl if star is not None else None, apvm_c, weno_order, weno_epsilon,
                                  [r._impl for r in (open or [])], weno_upwind.value, centered_order,
                                  _edge_bound(bound), flux._impl if flux is not None else None, weno_weights.value,
                                  depth_ratio, mass._impl if mass is not None else None)

    def edge_values(self, q: Form) -> Form:
        """The edge values of ``q``, one per edge, in the layout of the straight 1-forms."""
        qe = self.range.zeros()
        _core.trisk_q_edge_values(self._impl, q._impl, qe._impl)
        return qe

    def linearization(self, q: Form, F: Form) -> LinearOperator:
        """``p -> Q(p) F`` with the WENO weights, the blends of the bound and the factors of the cap frozen at ``q``.

        ``fix_right(F)`` for the centered and APVM edge values without a bound and a cap.
        """
        return _Wrapped(self.left, self.range, _core.trisk_q_linearization(self._impl, q._impl, F._impl))

    def exact_jacobian_left(self, q: Form, F: Form) -> LinearOperator:
        """``p -> d/dq (Q(q) F) p``, the exact derivative in ``q``.

        Mirror of :cpp:func:`declib::TriskQ::exact_jacobian_left`. For the WENO edge values the
        nonlinear weights are differentiated (the velocity is held); for the centered and APVM edge values it is :meth:`linearization`.
        With a bound or a cap the derivative is piecewise: use :meth:`piecewise_jacobian_left`.
        """
        return _Wrapped(self.left, self.range, _core.trisk_q_exact_jacobian_left(self._impl, q._impl, F._impl))

    def piecewise_jacobian_left(self, q: Form, F: Form) -> LinearOperator:
        """``p -> d/dq (Q(q) F) p``: :meth:`exact_jacobian_left`, or with a bound or a cap that of the active branch."""
        return _Wrapped(self.left, self.range, _core.trisk_q_piecewise_jacobian_left(self._impl, q._impl, F._impl))

    def velocity_derivative(self, q: Form, F: Form) -> LinearOperator | None:
        """The derivative of ``Q(q) F`` in the velocity, or ``None`` where it is zero.

        For the APVM edge values and WENO with :attr:`QWenoUpwind.SMOOTH`.
        """
        impl = _core.trisk_q_velocity_derivative(self._impl, q._impl, F._impl)
        return None if impl is None else _Wrapped(self.range, self.range, impl)

    def mass_derivative(self, q: Form, F: Form) -> LinearOperator | None:
        """The derivative of ``Q(q) F`` in the ``mass`` of the cap at a fixed ``q``, of the active branch.

        ``None`` without a cap.
        """
        impl = _core.trisk_q_mass_derivative(self._impl, q._impl, F._impl)
        return None if impl is None else _Wrapped(self._mass.space, self.range, impl)

    def node(self, q, F, u, h=None):
        """``Q(q; u) F`` as a node of expression graphs, with the velocity ``u`` as an input.

        Mirror of :cpp:func:`declib::TriskQ::node` with this operator's options (its ``velocity`` is not
        read). ``q``, ``F`` and ``u`` are :class:`~declib.composed.Expr` nodes of the twisted 0-forms,
        ``right`` and the straight 1-forms. Derivatives: exact in ``F`` and in ``q`` (for WENO the weights
        are differentiated, :meth:`exact_jacobian_left`); in ``u``
        :meth:`velocity_derivative` for APVM and WENO with :attr:`QWenoUpwind.SMOOTH`, zero for WENO with
        :attr:`QWenoUpwind.SIGN` (derivatives of the active branch). With a bound its upwind sides come from
        ``F``, and the derivatives in ``q`` and ``F`` are those of the active branch. With a cap
        (``depth_ratio``) the mass ``h`` is the fourth input, and the derivatives in ``q`` and ``h`` are those of
        the active branch. With the compiled evaluation the node runs as a generated kernel.
        """
        from declib.composed import Expr

        if (h is None) != (self.depth_ratio == 0):
            raise TypeError("the mass h is an input of the node with a cap by the depth, and only then")
        impl = _core.trisk_q_node(self._impl, q._impl, F._impl, u._impl, h._impl if h is not None else None)
        refs = (self,) + q._refs + F._refs + u._refs + (h._refs if h is not None else ())
        return Expr._make(impl, self.range, refs)


def trisk_potential_vorticity(eta: Form, h: Form, R: TriskR) -> Form:
    """The potential vorticity ``q = eta / (R h)``, a twisted 0-form.

    Mirror of :cpp:func:`declib::trisk_potential_vorticity`. ``eta`` is the
    absolute vorticity (straight 2-form) and ``h`` the mass (twisted
    2-form, the domain of ``R``).
    """
    q = h.space.manifold.space(0, Orientation.TWISTED).zeros()
    _core.trisk_potential_vorticity(eta._impl, h._impl, R._impl, q._impl)
    return q


def trisk_cell_measures(space: FormSpace) -> Form:
    """The measures ``|c|`` of the twisted 2-cells, a twisted 2-form.

    Mirror of :cpp:func:`declib::trisk_cell_measures`. The measures that
    :class:`MassFlux`, :class:`MassFluxRatio` and :class:`KineticEnergy`
    divide by; use them for the depth ``h / |c|`` in the shallow water
    energy and Bernoulli function.
    """
    m = space.zeros()
    _core.trisk_cell_measures(space._impl, m._impl)
    return m


class DepthReconstruction(enum.Enum):
    """The face density of :class:`MassFluxRatio`. Mirror of :cpp:enum:`declib::DepthReconstruction`."""

    CENTERED = "centered"
    """``r = 1``, the unmodified mass flux (the default)."""
    UPWIND = "upwind"
    """The density of the twisted 2-cell upwind of the edge (first order)."""
    WENO = "weno"
    """Jiang-Shu WENO of order 3 or 5 along the line of twisted 2-cells across the edge, upwind-biased."""


class MassFluxRatio(LinearOperator):
    """The energy-conserving upwinded mass flux ratio ``F -> r F``, frozen at ``(h, F)``.

    Mirror of :cpp:class:`declib::MassFluxRatio`. ``r_e = h^_e / h_e`` with
    ``h^_e`` the density of ``h`` reconstructed at the twisted edge ``e`` by
    :class:`DepthReconstruction`, upwinded by the sign of ``F_e``, and
    ``h_e`` the edge depth of Phi. The shallow water equations
    ``h_t = -d~(r F)``, ``u_t = -Q(q) F - r dB`` (with
    :meth:`pairing_adjoint` for ``r dB``) conserve energy exactly for every
    reconstruction. Diagonal on the twisted 1-forms; ``h`` and ``F`` are
    held by reference: updating them updates ``r``.

    Parameters
    ----------
    h : Form
        The mass, a scalar twisted 2-form on a 2D structured grid.
    F : Form
        The flux, a scalar twisted 1-form (its sign picks the upwind side).
    reconstruction : DepthReconstruction, default DepthReconstruction.CENTERED
        The face density.
    phi : PhiScheme, default PhiScheme.COMBINATORIAL
        The kinetic energy of the :class:`MassFlux` in use, whose edge depth
        is the denominator (the combinatorial one for ``HOLLINGSWORTH`` and
        ``CUSTOM``).
    weno_order : int, default 5
        3 or 5.
    weno_epsilon : float, default 1e-6
        The epsilon of the WENO smoothness weights.
    blend : float, default 0.75
        ``alpha`` of ``PhiScheme.BLENDED``.
    bound : EdgeBound or EdgeBoundOptions, default EdgeBound.NONE
        The bound of the face density: a layer that stays nonnegative, or keeps local bounds up to compression and
        expansion. It covers every edge, those next to cells cut by walls and the centered rule included. Energy
        and mass stay exact. Keep a thin layer rather than none: an edge whose upwind cell is empty feels no
        pressure gradient.
    weno_weights : WenoWeights, default WenoWeights.JIANG_SHU
        The WENO weights, ``JIANG_SHU`` or ``Z``.
    """

    def __init__(self, h: Form, F: Form, reconstruction: DepthReconstruction = DepthReconstruction.CENTERED,
                 phi: PhiScheme = PhiScheme.COMBINATORIAL, weno_order: int = 5, weno_epsilon: float = 1e-6,
                 blend: float = 0.75, bound: EdgeBound | EdgeBoundOptions = EdgeBound.NONE,
                 weno_weights: WenoWeights = WenoWeights.JIANG_SHU):
        self.domain = F.space
        self.range = F.space
        self.reconstruction = reconstruction
        self.bound = bound
        self._forms = (h, F)
        self._handle = _core.MassFluxRatio(h._impl, F._impl, reconstruction.value, phi.value, weno_order,
                                           weno_epsilon, blend, _edge_bound(bound), weno_weights.value)
        self._impl = self._handle.op()

    def pairing_adjoint(self) -> LinearOperator:
        """``r`` on the straight 1-forms, for the gradient term ``r dB``."""
        S1 = self.domain.manifold.space(1, Orientation.STRAIGHT)
        return _Wrapped(S1, S1, self._handle.pairing_adjoint())

    def ratio(self) -> Form:
        """The ratio ``r``, one value per edge, in the layout of the twisted 1-forms."""
        r = self.range.zeros()
        self._handle.ratio(r._impl)
        return r

    def mass_derivative(self, G: Form) -> LinearOperator:
        """``dh -> G * (dr/dh dh)``, twisted 2-forms to the forms of ``G``.

        ``G`` is a twisted 1-form (the flux) or a straight one (the gradient factor
        :meth:`pairing_adjoint`). Exact for :attr:`DepthReconstruction.UPWIND` (and zero for
        :attr:`DepthReconstruction.CENTERED`) without a bound; with frozen weights for
        :attr:`DepthReconstruction.WENO` and frozen blends with a bound. ``G`` is held by reference.
        """
        T2 = self.domain.manifold.space(2, Orientation.TWISTED)
        return _Wrapped(T2, G.space, self._handle.mass_derivative(G._impl))

    def exact_mass_derivative(self, G: Form) -> LinearOperator:
        """``dh -> G * (dr/dh dh)`` with the WENO weights differentiated.

        Mirror of :cpp:func:`declib::MassFluxRatio::exact_mass_derivative`: the exact derivative in the
        mass for every reconstruction (the upwind side, fixed by the signs of the flux, is held). It
        equals :meth:`mass_derivative` except for :attr:`DepthReconstruction.WENO` and with a bound (then the
        derivative of the active branch). ``G`` is held by reference.
        """
        T2 = self.domain.manifold.space(2, Orientation.TWISTED)
        return _Wrapped(T2, G.space, self._handle.exact_mass_derivative(G._impl))

    @staticmethod
    def node(h, F, G, reconstruction: DepthReconstruction = DepthReconstruction.CENTERED,
             phi: PhiScheme = PhiScheme.COMBINATORIAL, weno_order: int = 5, weno_epsilon: float = 1e-6,
             blend: float = 0.75, part: str = "flux", bound: EdgeBound | EdgeBoundOptions = EdgeBound.NONE,
             weno_weights: WenoWeights = WenoWeights.JIANG_SHU):
        """``r(h, F) * G`` as a node of expression graphs, with the mass and the flux as inputs.

        Mirror of :cpp:func:`declib::MassFluxRatio::node`. ``h``, ``F`` and ``G`` are
        :class:`~declib.composed.Expr` nodes of the twisted 2-forms, the twisted 1-forms and, for
        ``part="flux"``, the twisted 1-forms (``part="gradient"``: the straight 1-forms, the factor of the
        gradient term). Derivatives: exact in ``G`` and in ``h`` (for :attr:`DepthReconstruction.WENO` the
        weights are differentiated, :meth:`exact_mass_derivative`); zero in ``F`` (its signs only, the
        derivative of the active branch); with a ``bound`` that in ``h`` is of the active branch too. With the
        compiled evaluation the node runs as a generated kernel. The other parameters are those of the constructor.
        """
        from declib.composed import Expr

        impl = _core.mass_flux_ratio_node(h._impl, F._impl, G._impl, reconstruction.value, phi.value, weno_order,
                                          weno_epsilon, blend, part, _edge_bound(bound), weno_weights.value)
        return Expr._make(impl, G.space, h._refs + F._refs + G._refs)


class TriskWallClosure:
    """The wall closure of the TRiSK shallow water equations with ``GridMapping.twisted_on_primal``.

    Mirror of :cpp:class:`declib::TriskWallClosure`. The velocity's
    wall-crossing values are held at zero on the closed walls;
    :meth:`set_wall_bernoulli` writes the wall Bernoulli values ``B_w`` (the
    multipliers of that constraint) into the natural data of ``B``, and
    :meth:`wall_circulation_tendency` gives ``du_b/dt = -d_b B_w`` for the
    wall circulation ``u_b``, the velocity's natural data. Energy, mass,
    total circulation and potential vorticity compatibility are then exact.

    On open faces the wall-crossing velocities are free, ``B_w`` is boundary
    data (set it before :meth:`set_wall_bernoulli`, which keeps it, for
    example with :meth:`set_radiation_bernoulli`), and the circulation
    tendency gains the PV flux of the open edges (pass ``q``, ``F`` and
    ``q_in`` to :meth:`wall_circulation_tendency`). Mass, energy and total
    circulation then change only by boundary fluxes:
    ``-sum F_out``, ``-sum B_w F_out`` and ``-sum q_w F_out``.

    Parameters
    ----------
    velocity : FormSpace
        Scalar straight 1-forms on a 2D structured grid with walls and
        ``GridMapping.twisted_on_primal``.
    star : LinearOperator, optional
        The Hodge star of the mass flux, checked when given: it must be
        diagonal (zero wall-crossing velocities then give zero wall flux).
    open : list of declib.forms.BoundaryRegion, optional
        The open faces.
    """

    def __init__(self, velocity: FormSpace, star: LinearOperator | None = None,
                 open: list[BoundaryRegion] | None = None):
        self.velocity_space = velocity
        self.bernoulli_space = velocity.manifold.space(0, Orientation.STRAIGHT)
        self.wall_circulation_space = velocity.boundary_space()
        self.open = list(open or [])
        self._impl = _core.TriskWallClosure(velocity._impl, star._impl if star is not None else None,
                                            [r._impl for r in self.open])

    def set_wall_bernoulli(self, QF: Form, B: Form) -> None:
        """Write ``B_w`` into the natural data of ``B`` on the closed walls, so that ``Q F + dB``
        vanishes on their wall-crossing edges; the data on open edges are kept."""
        self._impl.set_wall_bernoulli(QF._impl, B._impl)

    def set_radiation_bernoulli(self, F: Form, gravity: float, depth: float, B: Form) -> None:
        """Write the radiation (Flather-type) values ``B_w = g H + F_out / lam`` on the open edges.

        ``lam = |w| sqrt(g H) / g``, with ``H`` the external depth at rest.
        The available energy ``E - g H M`` then cannot grow.
        """
        self._impl.set_radiation_bernoulli(F._impl, gravity, depth, B._impl)

    def wall_circulation_tendency(self, B: Form, q: Form | None = None, F: Form | None = None,
                                  q_in: Form | None = None) -> Form:
        """``du_b/dt``, a form of the velocity's boundary space.

        ``-d_b B_w``, plus with open faces the PV flux of the open edges:
        each sends ``-q_w F_out / 2`` into the vorticity of the dual cells of
        its two ends. ``q`` is the potential vorticity, ``F`` the flux and
        ``q_in`` a twisted 0-form whose values at the boundary vertices are
        the inflow potential vorticity; ``q_w`` is the mean of ``q_in`` at
        the edge's ends where the flux enters, of ``q`` where it leaves.
        """
        out = self.wall_circulation_space.zeros()
        self._impl.wall_circulation_tendency(B._impl, out._impl, q._impl if q is not None else None,
                                             F._impl if F is not None else None,
                                             q_in._impl if q_in is not None else None)
        return out

    def wall_bernoulli_node(self, QF, B):
        """:meth:`set_wall_bernoulli` as a node of expression graphs: ``B`` with the wall values ``B_w``.

        Mirror of :cpp:func:`declib::TriskWallClosure::wall_bernoulli_node`. ``QF`` (straight
        1-forms) and ``B`` (straight 0-forms) are :class:`~declib.composed.Expr` nodes; the result is
        ``B`` with ``B_w = B_c - (Q F)_e / s_e`` on the closed walls (so ``Q F + dB`` vanishes on their
        wall-crossing edges) and the data of ``B`` on the open ones. Linear, with exact derivatives
        whose transposes carry the data parts.
        """
        from declib.composed import Expr

        return Expr._make(self._impl.wall_bernoulli_node(QF._impl, B._impl), self.bernoulli_space,
                          (self,) + QF._refs + B._refs)

    def radiation_bernoulli_node(self, F, B, gravity: float, depth: float):
        """:meth:`set_radiation_bernoulli` as a node: ``B`` with ``g H + F_out / lam`` on the open walls.

        Mirror of :cpp:func:`declib::TriskWallClosure::radiation_bernoulli_node`. ``F`` (twisted
        1-forms) and ``B`` are :class:`~declib.composed.Expr` nodes; the other data of ``B`` are kept.
        Affine, with exact derivatives.
        """
        from declib.composed import Expr

        return Expr._make(self._impl.radiation_bernoulli_node(F._impl, B._impl, gravity, depth),
                          self.bernoulli_space, (self,) + F._refs + B._refs)

    def circulation_tendency_node(self, ut, B, q=None, F=None, q_in=None):
        """:meth:`wall_circulation_tendency` as a node: the velocity tendency ``ut`` with ``du_b/dt``
        as its natural data.

        Mirror of :cpp:func:`declib::TriskWallClosure::circulation_tendency_node`. ``ut`` (usually
        ``-(Q F + dB)``) is an :class:`~declib.composed.Expr` of straight 1-forms whose owned values
        the result keeps, ``B`` one of straight 0-forms; with open faces also pass ``q``, ``F`` and
        ``q_in``. Exact derivatives, the active branch in ``F`` (the upwind side).

        Raises
        ------
        TypeError
            If only some of ``q``, ``F`` and ``q_in`` are given, or they do not match the open faces.
        """
        from declib.composed import Expr

        extra = [e for e in (q, F, q_in) if e is not None]
        if extra and len(extra) != 3:
            raise TypeError("TriskWallClosure.circulation_tendency_node: pass q, F and q_in together")
        impl = self._impl.circulation_tendency_node(ut._impl, B._impl,
                                                    *(e._impl for e in (q, F, q_in)) if extra else ())
        refs = (self,) + ut._refs + B._refs + sum((e._refs for e in extra), ())
        return Expr._make(impl, self.velocity_space, refs)


class TriskOpenBoundary:
    """Open boundaries of the TRiSK shallow water equations with ``GridMapping.straight_on_primal``.

    Mirror of :cpp:class:`declib::TriskOpenBoundary`. The half dual cell of
    a boundary vertex ``v`` on an open face ``f`` exchanges mass through its
    extended boundary dual edge in ``f``, the slot ``(v, f)``: the natural
    data of the flux ``F`` (one value per slot, two at a vertex on two open
    faces), which the twisted exterior derivative, :class:`TriskW` and
    :class:`TriskQ` (with the same ``open`` faces) read. In ``Q`` the slot
    column of a wall edge takes the boundary data of ``q`` at the edge's
    midpoint as its coefficient, which :meth:`set_open_pv` writes. With the
    outward slot fluxes ``F_b`` and the boundary Bernoulli values
    ``B*_b = B_v + sum_e s_e (R / D_S) q_e F_e`` (``s_e`` the sign of the
    topological pairing on ``e``), mass, energy and total
    circulation (``QWallRule.LOOP_MEAN``) change exactly by
    ``-sum F_b`` (:meth:`outward_flux`), ``-sum B*_b F_b``
    (:meth:`energy_flux`) and ``-sum qbar_b F_b`` (:meth:`pv_flux`), and
    ``q = 1`` (data 1) stays 1. With ``GridMapping.twisted_on_primal`` use
    :class:`TriskWallClosure`.

    Parameters
    ----------
    fluxes : FormSpace
        Scalar twisted 1-forms on a 2D structured grid with
        ``GridMapping.straight_on_primal``.
    open : list of declib.forms.BoundaryRegion
        The open faces.
    weights : TriskWeights, default TriskWeights.METRIC
        The weights of the ``R`` that ``W`` and ``Q`` use.
    """

    def __init__(self, fluxes: FormSpace, open: list[BoundaryRegion],
                 weights: TriskWeights = TriskWeights.METRIC):
        self.flux_space = fluxes
        self.pv_space = fluxes.manifold.space(0, Orientation.TWISTED)
        self.bernoulli_space = fluxes.manifold.space(0, Orientation.STRAIGHT)
        self.open = list(open)
        self._impl = _core.TriskOpenBoundary(fluxes._impl, [r._impl for r in self.open], weights.value)

    def set_open_pv(self, F: Form, q_in: Form, q: Form) -> None:
        """Write the boundary data of ``q`` on the open wall edges.

        The boundary data of ``q_in`` where the flux enters, the value of the
        cell next to the edge where it leaves; the direction is the sign of
        the outward slot fluxes of ``F`` at the edge's two ends. The data on
        the closed walls are kept.
        """
        self._impl.set_open_pv(F._impl, q_in._impl, q._impl)

    def set_radiation_flux(self, B: Form, q: Form, gravity: float, depth: float, F: Form) -> None:
        """Write the radiation (Flather-type) slot fluxes ``F_b = lam (B*_b - g H)`` into ``F``.

        ``lam = |b| sqrt(g H) / g``, with ``H`` the external depth at rest
        and ``|b|`` the length of the slot. The available energy
        ``E - g H M`` then cannot grow.
        """
        self._impl.set_radiation_flux(B._impl, q._impl, gravity, depth, F._impl)

    def outward_flux(self, F: Form) -> float:
        """``sum F_b``, the outward slot fluxes of ``F``."""
        return self._impl.outward_flux(F._impl)

    def energy_flux(self, B: Form, q: Form, F: Form) -> float:
        """``sum B*_b F_b``."""
        return self._impl.energy_flux(B._impl, q._impl, F._impl)

    def pv_flux(self, q: Form, F: Form) -> float:
        """``sum qbar_b F_b`` with ``qbar_b = sum_e R q_e``."""
        return self._impl.pv_flux(q._impl, F._impl)

    def open_pv_node(self, F, q_in, q):
        """:meth:`set_open_pv` as a node of expression graphs: ``q`` with the data of the open wall edges.

        Mirror of :cpp:func:`declib::TriskOpenBoundary::open_pv_node`. ``F`` (twisted 1-forms, whose
        slot data pick the side), ``q_in`` and ``q`` (twisted 0-forms) are
        :class:`~declib.composed.Expr` nodes. Exact derivatives in ``q_in`` and ``q``, the active
        branch (zero) in ``F``.
        """
        from declib.composed import Expr

        return Expr._make(self._impl.open_pv_node(F._impl, q_in._impl, q._impl), self.pv_space,
                          (self,) + F._refs + q_in._refs + q._refs)

    def radiation_flux_node(self, B, q, F, gravity: float, depth: float):
        """:meth:`set_radiation_flux` as a node: ``F`` with the slot fluxes ``lam (B*_b - g H)``.

        Mirror of :cpp:func:`declib::TriskOpenBoundary::radiation_flux_node`. ``B`` (straight
        0-forms), ``q`` (twisted 0-forms, whose boundary data ``B*`` reads) and ``F`` (twisted 1-forms)
        are :class:`~declib.composed.Expr` nodes. Exact first and second derivatives.
        """
        from declib.composed import Expr

        return Expr._make(self._impl.radiation_flux_node(B._impl, q._impl, F._impl, gravity, depth),
                          self.flux_space, (self,) + B._refs + q._refs + F._refs)

    def slot_flux_node(self, F, *face_fluxes):
        """``F`` with the slot fluxes of one flux per open face, a node of expression graphs.

        Mirror of :cpp:func:`declib::TriskOpenBoundary::slot_flux_node`. The slot of a boundary vertex in
        the ``k``-th open face (in the order of the axes, low before high) takes all of what the natural
        data of ``face_fluxes[k]`` carry out of the cell of that vertex. Use it for data that come from
        boundary forms, whose cells bend around the corners of the box. Linear.
        """
        from declib.composed import Expr

        x = (F,) + face_fluxes
        return Expr._make(self._impl.slot_flux_node([e._impl for e in x]), self.flux_space,
                          (self,) + tuple(r for e in x for r in e._refs))


class Functional:
    """A differentiable scalar functional, such as an energy.

    Mirror of :cpp:class:`declib::Functional`. The gradient lives in
    ``domain.dual_space()``.
    """

    domain: FormSpace
    """Space of arguments."""

    def value(self, x: Form) -> float:
        """:math:`\\mathcal{F}(x)`."""
        raise NotImplementedError

    def gradient(self, x: Form, g: Form) -> None:
        """Write :math:`\\delta\\mathcal{F}/\\delta x` into ``g``."""
        raise NotImplementedError

    def hessian_action(self, x: Form, v: Form, h: Form) -> None:
        """Write the Hessian action :math:`D^2\\mathcal{F}(x)[v, \\cdot]` into ``h``, in ``domain.dual_space()``.

        The derivative of :meth:`gradient` in the direction ``v``. Raises ``TypeError`` by default.
        See :cpp:func:`declib::Functional::hessian_action`.
        """
        raise TypeError(f"{type(self).__name__}: no Hessian action")


def _materials(materials: dict[int, Material] | None) -> dict:
    return {int(j): w._impl for j, w in (materials or {}).items() if w is not None}


def codifferential(space, scheme: HodgeScheme | HodgeOptions = HodgeScheme.DIAGONAL,
                   materials: dict[int, Material] | None = None):
    """Codifferential :math:`\\delta = (-1)^{n(k+1)+1} \\star d \\star` on ``space``.

    With ``materials`` (a dict from degree :math:`j` to the
    :class:`~declib.material.Material` :math:`w_j`) it is the weighted codifferential
    :math:`\\delta_w = \\pm \\star_{w_{k-1}}^{-1} d \\star_{w_k}`. Mirror of
    :cpp:func:`declib::codifferential`.

    Given an :class:`~declib.composed.Expr` instead of a space, returns the
    expression :math:`\\delta_w u`, which reads the
    :math:`\\mathrm{tr}\\star_w u` data of the
    :class:`~declib.forms.NaturalCondition` of its space (an affine expression).
    """
    if not isinstance(space, FormSpace):
        return _expr_result(_core.expr_codifferential(space._impl, _hodge(scheme), _materials(materials)), space,
                            space.space.type.degree - 1)
    t = space.type
    target = space.manifold.space(t.degree - 1, t.orientation, t.bundle)
    return _Wrapped(space, target, _core.codifferential(space._impl, _hodge(scheme), _materials(materials)))


def _expr_result(impl, u, degree: int):
    from declib.composed import Expr

    t = u.space.type
    return Expr._make(impl, u.space.manifold.space(degree, t.orientation, t.bundle), u._refs)


@dataclasses.dataclass
class HodgeLaplacianTerms:
    """The terms of the Hodge Laplacian of an expression; mirror of :cpp:struct:`declib::HodgeLaplacianTerms`.

    Members are :class:`~declib.composed.Expr` nodes, ``None`` where the
    term vanishes for the degree.
    """

    codifferential: object
    """:math:`\\sigma = \\delta_w u` with :math:`\\mathrm{tr}\\star_w u`; ``None`` for 0-forms."""
    derivative_of_codifferential: object
    """:math:`d(P\\sigma + g_\\sigma)` or :math:`d\\sigma` with :math:`\\mathrm{tr}\\,\\delta_w u`; ``None`` for 0-forms."""
    codifferential_of_derivative: object
    """:math:`\\delta_w du` with :math:`\\mathrm{tr}\\star_w du`; ``None`` for :math:`n`-forms."""


def hodge_laplacian_terms(u, scheme: HodgeScheme | HodgeOptions = HodgeScheme.DIAGONAL,
                          materials: dict[int, Material] | None = None) -> HodgeLaplacianTerms:
    """The terms of :func:`hodge_laplacian` of the expression ``u``, for mixed formulations.

    Mirror of :cpp:func:`declib::hodge_laplacian_terms`.
    """
    k = u.space.type.degree
    c, dc, cd = _core.expr_hodge_laplacian_terms(u._impl, _hodge(scheme), _materials(materials))
    return HodgeLaplacianTerms(
        _expr_result(c, u, k - 1) if c is not None else None,
        _expr_result(dc, u, k) if dc is not None else None,
        _expr_result(cd, u, k) if cd is not None else None,
    )


def set_natural_values(space: FormSpace, x: Form) -> None:
    """Write the :math:`\\mathrm{tr}\\,u` data of the natural conditions of ``space`` into ``x``.

    For a space hosted on the dual complex; see
    :cpp:func:`declib::set_natural_values`.
    """
    _core.set_natural_values(space._impl, x._impl)


def hodge_laplacian(space, scheme: HodgeScheme | HodgeOptions = HodgeScheme.DIAGONAL,
                    materials: dict[int, Material] | None = None):
    """Hodge Laplacian :math:`\\Delta = d\\delta + \\delta d` on ``space``.

    With essential conditions on a :math:`k`-form space, :math:`k \\ge 1`, it
    is the Laplacian of the relative complex,
    :math:`d P \\delta + \\delta d`, where :func:`boundary_projection` zeroes
    :math:`\\delta u` on the essential faces; :func:`apply_essential` then fixes
    :math:`u` there. Mirror of :cpp:func:`declib::hodge_laplacian`.

    With ``materials`` (degree :math:`j` to :class:`~declib.material.Material`
    :math:`w_j`; missing degrees mean :math:`w_j = 1`) it is the weighted
    Laplacian :math:`L_w = d \\delta_w + \\delta_w d`, whose product with
    ``mass(space, materials=materials)`` is symmetric.

    Given an :class:`~declib.composed.Expr` ``u`` instead of a space, returns
    the affine expression of the Laplacian with the boundary data of the
    conditions of ``u.space``: :math:`\\mathrm{tr}\\,\\delta_w u` from
    :class:`~declib.forms.EssentialCondition` and
    :class:`~declib.forms.NaturalCondition`, :math:`\\mathrm{tr}\\star_w u`
    and :math:`\\mathrm{tr}\\star_w du` from natural conditions. Build a
    :class:`~declib.composed.ComposedOperator` from it and solve with
    :class:`~declib.solvers.LinearProblem`, which moves the constant part to
    the right-hand side. Mirror of
    :cpp:func:`declib::hodge_laplacian`.
    """
    if not isinstance(space, FormSpace):
        return _expr_result(_core.expr_hodge_laplacian(space._impl, _hodge(scheme), _materials(materials)), space,
                            space.space.type.degree)
    return _Wrapped(space, space, _core.hodge_laplacian(space._impl, _hodge(scheme), _materials(materials)))


def mass(space: FormSpace, scheme: HodgeScheme | HodgeOptions = HodgeScheme.DIAGONAL,
         materials: dict[int, Material] | None = None) -> LinearOperator:
    """Mass matrix :math:`M : V \\to V^*` of the :math:`L^2` inner product (weighted by :math:`w_k` of ``materials``)."""
    return _Wrapped(space, space.dual_space(), _core.mass(space._impl, _hodge(scheme), _materials(materials)))


def lie_derivative(X: Form, space: FormSpace, scheme: ExtrusionScheme) -> LinearOperator:
    """Lie derivative :math:`L_X = d\\, i_X + i_X\\, d` on ``space`` as a linear operator.

    ``X`` is as for :class:`InteriorProduct`. The scheme must be linear in the
    form (centered or upwind, see :attr:`ExtrusionScheme.is_linear_in_form`);
    use :class:`LieDerivative` for WENO and for limited schemes. Mirror of :cpp:func:`declib::lie_derivative`.
    """
    return _Wrapped(space, space, _core.lie_derivative(X._impl, space._impl, *scheme._args()))


class LieDerivative(NonlinearOperator):
    """The Lie derivative :math:`\\alpha \\mapsto L_X \\alpha = d\\, i_X \\alpha + i_X\\, d\\alpha` for any extrusion scheme.

    Mirror of :cpp:class:`declib::LieDerivative`. Works with the centered,
    upwind, WENO3 and WENO5 reconstructions; with WENO it is nonlinear in
    :math:`\\alpha`. :meth:`jacobian` is the exact Jacobian when
    :attr:`has_exact_jacobian` (centered, upwind, and schemes that are
    differentiable in the form, :attr:`ExtrusionScheme.is_differentiable_in_form`),
    and the Picard linearization (the reconstruction frozen at :math:`\\alpha`)
    otherwise; :meth:`approximate_jacobian` is always the Picard linearization.
    ``X`` is held by reference, as for :class:`InteriorProduct`.

    Bundle-valued forms use the global Cartesian frame: trivial bundles are
    advected componentwise, and the tangent and cotangent bundles add the
    fiber term :math:`-\\partial_b X^a\\, T^b` or
    :math:`+\\partial_a X^b\\, \\omega_b` (from :class:`VelocityGradient`;
    exact for affine :math:`X`, second order otherwise; one-sided stencils on non-periodic axes).
    Custom bundles raise ``TypeError``.

    With ``fiber="adjoint"``, for covector-valued twisted :math:`n`-forms
    :math:`m` and ``X`` a velocity :math:`u` in ``space.dual_space()``, the
    fiber term is :math:`-K_m^\\dagger u`, the pairing adjoint of the
    transport term :math:`K_m w = d\\, i_w m` (reconstruction frozen at
    :math:`(u, m)`), so that :math:`\\langle L_u m, u \\rangle = 0` for every
    scheme. On a grid with a non-periodic axis it needs the form on the
    primal complex and second-order velocity interpolation, and reads the
    exterior values of ``X`` beyond the boundary faces.

    With a ``density`` :math:`\\rho` (a twisted scalar :math:`n`-form), ``X``
    is a mass flux :math:`F` and the operator transports by
    :math:`F / \\bar\\rho` (:class:`DensityWeightedVelocity`), recomputed when
    :math:`F` or :math:`\\rho` change. With ``advected_density=True`` the
    density is the form itself (twisted scalar :math:`n`-forms):
    :math:`\\rho \\mapsto L_{F/\\bar\\rho}\\, \\rho`, whose Jacobian differentiates
    through :math:`\\bar\\rho`.

    Parameters
    ----------
    X : Form
        The vector field: a twisted scalar :math:`(n-1)`-form or a straight
        vector-valued 0-form; the mass flux with a ``density``.
    space : FormSpace
        Space of :math:`k`-forms, scalar or valued in a trivial, tangent or
        cotangent bundle.
    scheme : ExtrusionScheme
        Interior product scheme.
    fiber : str
        ``"gradient"`` (the default) or ``"adjoint"``: how the fiber term of
        the tangent and cotangent bundles is built.
    density : Form, optional
        The density :math:`\\rho`, held by reference.
    advected_density : bool
        The density is the form the operator acts on (``density`` must then
        be ``None``).
    density_order : int
        Order of the face density :math:`\\bar\\rho`, 2 or 4.
    carrier : Form, optional
        A density :math:`\\rho` in ``space`` that carries the form: mixing-ratio transport
        :math:`L_X \\alpha = d(\\hat\\sigma\\, i_X \\rho)` with the limited ratio :math:`\\hat\\sigma` of
        :math:`\\alpha / \\rho` (:cpp:member:`declib::LieOptions::mixing_ratio`). Not with a ``density``.
    lower, upper : float
        Global bounds of the ratio.
    reference : Form, optional
        A reference state :math:`\\alpha_{\\mathrm{ref}}` in ``space``
        (:cpp:member:`declib::LieOptions::reference`): both interior products reconstruct the
        deviation and add the reference's centered face values (the second one with
        :math:`d\\alpha_{\\mathrm{ref}}`), so :math:`L_X \\alpha_{\\mathrm{ref}}` is the centered Lie
        derivative of the reference for every scheme. With ``fiber="adjoint"`` the fiber term reads the
        same face values, so the operator does no work on ``X``. A face bound limits the total, of 0-forms its
        slopes; with a ``carrier`` only as a ratio reference (finite ``lower`` or ``upper``
        limit the ratio). A limiter that reads the reference has the derivative of its active branch
        (``piecewise_jacobian``), the upwind scheme's too. In cells cut by walls the reference needs exterior values where the form has them, and the
        limits are those of :class:`InteriorProduct`, with the derivatives of their active branch. Held by reference.
    reference_carrier : Form, optional
        :math:`\\rho_{\\mathrm{ref}}` of a ratio reference (needs ``carrier``), as for
        :class:`InteriorProduct`. Held by reference.
    reference_face_values : Form, optional
        Supplied reference face values (:math:`n`-forms only), as for :class:`InteriorProduct`. Held by
        reference.
    reference_face_order : int
        Order of the centered reference face values, 2, 4 or 6, as for :class:`InteriorProduct`.
    reference_single_pass : bool
        One kernel pass for an offset reference on scalar :math:`n`-forms, as for :class:`InteriorProduct`.
    volume : bool
        The volume form as the carrier, as for :class:`InteriorProduct`: local bounds of the density
        :math:`L_X` transports. Not with a ``carrier`` or ``density``.
    flux_limiter : ~declib.limiters.LimitedFlux, optional
        Limit the scheme's flux inside a time step (:cpp:member:`declib::LieOptions::flux_limiter`): an Euler
        step of the size ``time_step``, and every SSP Runge-Kutta method made of such steps, keeps the bounds
        of the limiter up to the full upwind Courant number, for any scheme. Twisted scalar :math:`n`-forms and
        ``X`` a flux; not with a ``carrier`` or ``volume``. With a ``reference`` the bounds are those of the
        deviation from it.
    rate_limiter : ~declib.limiters.LimitedRate, optional
        For 0-forms, limit the whole of :math:`L_X f` at each point inside a time step
        (:cpp:member:`declib::LieOptions::rate_limiter`): an Euler step of the size ``time_step``, and every SSP
        Runge-Kutta method made of such steps, keeps the values in the range around each point, for any scheme and any
        step. Values that enter through a wall count there. With a ``reference`` the local bounds are those of the
        deviation from it.
    time_step : float or Form, optional
        The step for ``flux_limiter`` or ``rate_limiter``, a number or a form of its ``steps``, held by reference: the attribute
        ``time_step`` is that form, and ``time_step.fill(dt)`` changes the step.
    moving_volume : bool
        With ``flux_limiter``, bound the density relative to the volume that ``X`` moves, so that a flow that
        compresses may raise it; ``False`` for the volume at rest.
    gradient_order : int
        2 (the default) or 4: the order of the fiber term of ``fiber="gradient"``
        (:cpp:member:`declib::LieOptions::gradient_order`).
    """

    def __init__(self, X: Form, space: FormSpace, scheme: ExtrusionScheme, fiber: str = "gradient",
                 density: Form | None = None, advected_density: bool = False, density_order: int = 2,
                 carrier: Form | None = None, lower: float = -math.inf, upper: float = math.inf,
                 reference: Form | None = None, reference_carrier: Form | None = None,
                 reference_face_values: Form | None = None, reference_face_order: int = 2,
                 reference_single_pass: bool = True, volume: bool = False, flux_limiter=None,
                 time_step: float | Form | None = None, moving_volume: bool = True, gradient_order: int = 2,
                 rate_limiter=None):
        self.domain = self.range = space
        self.scheme = scheme
        self._X = X
        self._density = density
        self.flux_limiter = flux_limiter
        self.rate_limiter = rate_limiter
        limiter = flux_limiter if flux_limiter is not None else rate_limiter
        if limiter is not None and time_step is not None and not isinstance(time_step, Form):
            time_step = limiter.steps.form([time_step])
        self.time_step = time_step
        self._carrier = carrier
        self.volume = bool(volume)
        self.reference = reference
        self.reference_carrier = reference_carrier
        self.reference_face_values = reference_face_values
        self.reference_face_order = reference_face_order
        self._impl = _core.LieDerivative(X._impl, space._impl, *scheme._args(), fiber,
                                         density._impl if density is not None else None, advected_density,
                                         density_order, carrier._impl if carrier is not None else None, lower,
                                         upper, reference._impl if reference is not None else None,
                                         reference_carrier._impl if reference_carrier is not None else None,
                                         reference_face_values._impl if reference_face_values is not None
                                         else None, reference_face_order, reference_single_pass, bool(volume),
                                         flux_limiter._impl if flux_limiter is not None else None,
                                         time_step._impl if time_step is not None else None, bool(moving_volume),
                                         gradient_order, rate_limiter._impl if rate_limiter is not None else None)

    def velocity(self) -> Form:
        """A copy of the velocity the operator uses: ``X``, or :math:`F / \\bar\\rho` with a density."""
        return Form._from_impl(self._X.space, self._impl.velocity())

    def apply(self, x: Form, y: Form) -> None:
        """Compute :math:`y = L_X x`."""
        self._impl.apply(x._impl, y._impl)

    def jacobian(self, x: Form) -> LinearOperator:
        """The exact Jacobian at ``x`` if :attr:`has_exact_jacobian`, else the Picard linearization.

        Follows later changes of ``x``.
        """
        return _Wrapped(self.domain, self.range, self._impl.jacobian(x._impl))

    @property
    def has_exact_jacobian(self) -> bool:
        """Whether :meth:`jacobian` is exact.

        ``True`` for the centered and upwind schemes and for schemes that are
        differentiable in the form (:attr:`ExtrusionScheme.is_differentiable_in_form`)
        without a ``carrier``, ``volume`` or ``fiber="adjoint"``; with an advected density only the
        centered scheme has an exact Jacobian. A ``reference`` does not change it.
        """
        return self._impl.has_exact_jacobian()

    def approximate_jacobian(self, x: Form) -> LinearOperator:
        """The Picard linearization at ``x`` (reconstruction frozen at ``x``), also when :meth:`jacobian` is exact."""
        return _Wrapped(self.domain, self.range, self._impl.approximate_jacobian(x._impl))

    def vector_field_jacobian(self, x: Form, *, hold_switch: bool = False) -> LinearOperator:
        """The derivative :math:`w \\mapsto L_w x` in the vector field, reconstruction frozen at ``(X, x)``.

        Mirror of ``LieDerivative::vector_field_jacobian`` in C++: a linear map from the
        space of ``X`` to the space of ``x``; applied to ``X`` (without exterior values) it gives
        :meth:`apply` of ``x``, and its :meth:`~LinearOperator.pairing_adjoint` gives the diamond terms
        of Lie-Poisson brackets. Follows later changes of ``X`` and ``x``. Not with a density.

        A smooth upwind switch adds its derivative, so that the map is the exact derivative but no longer
        gives :meth:`apply` when applied to ``X``. ``hold_switch=True`` leaves that term out
        (``SwitchDerivative::Held`` in C++), as Lie-Poisson brackets need.
        """
        return _Wrapped(self._X.space, self.range, self._impl.vector_field_jacobian(x._impl, hold_switch))

    def apply_jacobian(self, x: Form, v: Form, y: Form) -> None:
        """:math:`y = DL_X(x)\\, v` with :meth:`jacobian` (exact or Picard)."""
        self._impl.apply_jacobian(x._impl, v._impl, y._impl)

    def apply_jacobian_transpose(self, x: Form, w: Form, z: Form) -> None:
        """:math:`z = DL_X(x)^T w` with :meth:`jacobian` (exact or Picard), matrix-free."""
        self._impl.apply_jacobian_transpose(x._impl, w._impl, z._impl)

    @property
    def name(self) -> str:
        """Name used in error messages."""
        return self._impl.name()


class SkewInflow(enum.Enum):
    """How :class:`SkewLieDerivative` takes inflow data on non-periodic grids. Mirror of :cpp:enum:`declib::SkewInflow`."""

    SAT = "sat"
    """A simultaneous-approximation-term penalty toward the data."""
    STRONG = "strong"
    """The inflow unknowns are set to the data (:meth:`SkewLieDerivative.impose_inflow`)."""


class SkewLieDerivative(NonlinearOperator):
    """The skew-symmetric split form of the centered Lie derivative, conserving :math:`\\tfrac12 \\langle \\alpha, \\star \\alpha \\rangle`.

    Mirror of :cpp:class:`declib::SkewLieDerivative`. With :math:`A` the
    centered :math:`L_X` and :math:`M` the diagonal Hodge star it is
    :math:`S = \\tfrac12 (A - M^{-1} A^\\dagger M)`, skew in the energy inner
    product. On a grid with a non-periodic axis (primal-hosted scalar
    0-forms only) the exterior values of :math:`\\alpha` are extrapolated
    linearly from inside, and the inflow data :math:`g` (the exterior values
    of :math:`\\alpha` on the cells in the boundary, see
    :meth:`~declib.forms.Form.set_exterior_values`) enter by an SBP-SAT
    penalty (``SkewInflow.SAT``) or are imposed strongly with
    :meth:`impose_inflow` (``SkewInflow.STRONG``). The operator is affine in
    :math:`\\alpha`; :meth:`jacobian` is its linear part and its derivatives
    in the inflow data are exact, so as an :class:`~declib.composed.Expr`
    node behind :func:`~declib.composed.with_exterior_values` the data are a
    differentiable input. The boundary closure is assembled at creation, so
    ``X`` must not change afterwards: build a new operator instead.

    Parameters
    ----------
    X : Form
        The vector field, a twisted scalar :math:`(n-1)`-form (with exterior
        values on a non-periodic grid, for the velocity at the boundary).
    space : FormSpace
        Space of :math:`k`-forms (any degree on a periodic grid).
    scheme : ExtrusionScheme, optional
        The interior product scheme of :math:`A`; centered by default.
    inflow : SkewInflow, default SkewInflow.SAT
        The inflow treatment.
    """

    def __init__(self, X: Form, space: FormSpace, scheme: ExtrusionScheme | None = None,
                 inflow: SkewInflow = SkewInflow.SAT):
        scheme = ExtrusionScheme(Reconstruction.CENTERED) if scheme is None else scheme
        self.scheme = scheme
        self._X = X
        self._skew = _core.SkewLieDerivative(X._impl, space._impl, *scheme._args(), SkewInflow(inflow).value)
        self._core = _CoreNonlinear(space, space, self._skew.as_nonlinear())
        self._impl = self._core._impl
        self.domain = self.range = space

    @property
    def name(self) -> str:
        """Name used in error messages."""
        return self._core.name

    def apply(self, x: Form, y: Form) -> None:
        """Compute :math:`y = L x` (reading the exterior values of ``x`` on a non-periodic grid)."""
        self._core.apply(x, y)

    def jacobian(self, x: Form) -> LinearOperator:
        """The linear part, the same at every ``x``."""
        return self._core.jacobian(x)

    def apply_jacobian(self, x: Form, v: Form, y: Form) -> None:
        """:math:`y = L_0 v` with the linear part :math:`L_0`."""
        self._core.apply_jacobian(x, v, y)

    def apply_jacobian_transpose(self, x: Form, w: Form, z: Form) -> None:
        """:math:`z = L_0^T w`."""
        self._core.apply_jacobian_transpose(x, w, z)

    @property
    def inflow(self) -> SkewInflow:
        """The inflow treatment."""
        return SkewInflow(self._skew.inflow())

    @property
    def bounded(self) -> bool:
        """True if the grid has a non-periodic axis (and so a boundary closure)."""
        return self._skew.bounded()

    @property
    def linear(self) -> LinearOperator:
        """The linear part as an operator (also :meth:`jacobian` at every point)."""
        return _Wrapped(self.domain, self.range, self._skew.linear())

    def boundary_form(self) -> Form:
        """The diagonal boundary form :math:`B` as a new form: :math:`B_{ii}` on the cells in the boundary
        (negative on inflow cells), zero elsewhere."""
        return Form._from_impl(self.domain, self._skew.boundary_form())

    def inflow_cells(self) -> Form:
        """A new form, 1 on the inflow cells (:math:`B_{ii} < 0`) and 0 elsewhere."""
        return Form._from_impl(self.domain, self._skew.inflow_cells())

    def impose_inflow(self, alpha):
        """Set the inflow cells of ``alpha`` to its inflow data (its exterior values there, or zero).

        For ``SkewInflow.STRONG``; does nothing on a periodic grid. On a
        :class:`~declib.forms.Form` it works in place and returns ``None``;
        on an :class:`~declib.composed.Expr` it returns the node
        :func:`~declib.composed.impose_inflow`, affine in ``alpha`` and its
        exterior values.
        """
        from declib.composed import Expr, impose_inflow

        if isinstance(alpha, Expr):
            return impose_inflow(self, alpha)
        self._skew.impose_inflow(alpha._impl)
        return None

    def boundary_energy_rate(self, alpha: Form) -> float:
        """The boundary terms of :math:`\\frac{d}{dt} \\tfrac12 \\langle \\alpha, M \\alpha \\rangle` under
        :math:`\\dot\\alpha = -L\\alpha`, with :math:`M` taken positive.

        For ``SkewInflow.SAT`` the whole rate (outflow loss, inflow of the
        data's energy and the dissipative penalty); for ``SkewInflow.STRONG``
        the outflow loss and the energy flux of the data. Zero on a periodic grid.
        """
        return self._skew.boundary_energy_rate(alpha._impl)


class DensityWeightedVelocity:
    """The velocity flux :math:`X = F / \\bar\\rho` of a mass flux :math:`F` and a density :math:`\\rho`.

    Mirror of :cpp:class:`declib::DensityWeightedVelocity`: on each face,
    :math:`F` divided by the average of the densities of :math:`\\rho` on
    either side, so that :math:`i_X \\rho = F` for the centered scheme.

    With ``order=4`` the face density is a fourth-order average over the
    face and :math:`X` the fourth-order average of :math:`u \\cdot n`
    (rectilinear geometries with a stencil width of at least 2, structured
    mapped geometries with at least 3, and on open grids a density on the
    primal complex). On a mapped geometry the face density is interpolated on
    the reference grid, from the reference averages of the physical density,
    corrected for the variation of :math:`\\det J`.

    Parameters
    ----------
    flux_space : FormSpace
        Twisted scalar :math:`(n-1)`-forms.
    density_space : FormSpace
        Twisted scalar :math:`n`-forms.
    order : int
        Order of the face density, 2 or 4.
    """

    def __init__(self, flux_space: FormSpace, density_space: FormSpace, order: int = 2):
        self.flux_space, self.density_space = flux_space, density_space
        self._impl = _core.DensityWeightedVelocity(flux_space._impl, density_space._impl, order)

    @property
    def order(self) -> int:
        """Order of the face density, 2 or 4."""
        return self._impl.order()

    def jacobian(self, F: Form, rho: Form) -> LinearOperator:
        """The derivative :math:`\\partial X / \\partial \\rho` at ``(F, rho)``; follows later changes of both."""
        return _Wrapped(self.density_space, self.flux_space, self._impl.jacobian(F._impl, rho._impl))

    def apply(self, F: Form, rho: Form, X: Form) -> None:
        """Compute :math:`X = F / \\bar\\rho`."""
        self._impl.apply(F._impl, rho._impl, X._impl)

    def __call__(self, F, rho):
        """:math:`F / \\bar\\rho` as a new form, or for :class:`~declib.composed.Expr` arguments the node of
        expression graphs (:cpp:func:`declib::DensityWeightedVelocity::operator()`): linear in :math:`F`, with
        exact first and second derivatives in both arguments; the data of both are held fixed."""
        from declib.composed import Expr

        if isinstance(F, Expr) or isinstance(rho, Expr):
            return Expr._make(self._impl.node(F._impl, rho._impl), self.flux_space, (self,) + F._refs + rho._refs)
        X = self.flux_space.zeros()
        self.apply(F, rho, X)
        return X


def apply_essential(space: FormSpace | MultiFormSpace, A, x: Form | MultiForm, b: Form | MultiForm) -> None:
    """Impose the essential conditions of ``space`` on the system :math:`A x = b`.

    Writes the prescribed values into ``x``, zeros the constrained rows and
    columns of the ``petsc4py.PETSc.Mat`` ``A`` (unit diagonal, so ``A``
    stays symmetric if it was) and moves the known values to ``b``. See
    :cpp:func:`declib::apply_essential`.

    For a :class:`~declib.forms.MultiFormSpace`, ``x`` and ``b`` are
    multi-forms and ``A`` is a ``MATNEST`` or monolithic matrix from
    :meth:`MultiOperator.assemble`; the conditions of every component
    apply.
    """
    if isinstance(space, MultiFormSpace):
        _core.multi_apply_essential(space._impl, A, x._impl, b._impl)
        return
    _core.apply_essential(space._impl, A, x._impl, b._impl)


class MultiOperator(LinearOperator):
    """A block operator :math:`A : V_0 \\times V_1 \\times \\dots \\to W_0 \\times W_1 \\times \\dots`.

    Mirror of :cpp:class:`declib::MultiOperator`: the block kind of
    :class:`LinearOperator`. Block :math:`(i, j)` is a
    :class:`LinearOperator` from ``domains[j]`` to ``ranges[i]``, or
    ``None`` for a zero block. Call it on a
    :class:`~declib.forms.MultiForm` (a one-by-one block operator also on a
    :class:`~declib.forms.Form`), compose with ``@``, add, subtract, scale
    and transpose (:attr:`T`) as any :class:`LinearOperator`; an operator on
    forms in a sum or product is taken as a one-by-one block.
    :meth:`assemble` gives a ``MATNEST`` by default.

    Parameters
    ----------
    blocks : list
        The blocks by rows, each row a list of :class:`LinearOperator` or
        ``None``; all rows have the same length.
    domain, range : MultiFormSpace, optional
        The spaces, needed when a column or a row has only zero blocks;
        otherwise found from the blocks (with default component names).
    """

    def __init__(self, blocks, domain: MultiFormSpace | None = None, range: MultiFormSpace | None = None):
        rows = [list(r) for r in blocks]
        for r in rows:
            for A in r:
                if isinstance(A, MultiOperator):
                    if A.rows != 1 or A.cols != 1:
                        raise TypeError(f"MultiOperator: block {A.name} acts on several components")
        rows = [[A.as_operator() if isinstance(A, MultiOperator) else A for A in r] for r in rows]
        impl = _core.MultiOperator([[None if A is None else _impl_of(A) for A in r] for r in rows],
                                   None if domain is None else domain._impl,
                                   None if range is None else range._impl)
        n = len(rows[0]) if rows else len(domain)
        if domain is None:
            domain = MultiFormSpace._from_impl(
                [next(r[j].domain for r in rows if r[j] is not None) for j in builtins.range(n)], impl.domains())
        if range is None:
            range = MultiFormSpace._from_impl([next(A.range for A in r if A is not None) for r in rows], impl.ranges())
        self._domains, self._ranges, self._impl = domain, range, impl

    @classmethod
    def _from_impl(cls, domain: MultiFormSpace, range: MultiFormSpace, impl) -> MultiOperator:
        out = cls.__new__(cls)
        out._domains, out._ranges, out._impl = domain, range, impl
        return out

    @classmethod
    def _of(cls, A: LinearOperator) -> MultiOperator:
        """``A`` as a block operator: itself, or a one-by-one block of an operator on forms."""
        return A if isinstance(A, MultiOperator) else cls([[A]])

    @property
    def domains(self) -> MultiFormSpace:
        """Space of inputs, a multi-form space."""
        return self._domains

    @property
    def ranges(self) -> MultiFormSpace:
        """Space of outputs, a multi-form space."""
        return self._ranges

    @property
    def domain(self) -> FormSpace | None:
        """The only component of :attr:`domains`, or ``None`` when it has several."""
        return self._domains[0] if len(self._domains) == 1 else None

    @property
    def range(self) -> FormSpace | None:
        """The only component of :attr:`ranges`, or ``None`` when it has several."""
        return self._ranges[0] if len(self._ranges) == 1 else None

    @property
    def rows(self) -> int:
        """Number of block rows (components of the range)."""
        return self._impl.rows()

    @property
    def cols(self) -> int:
        """Number of block columns (components of the domain)."""
        return self._impl.cols()

    def block(self, i: int, j: int) -> LinearOperator | None:
        """Block :math:`(i, j)`, or ``None`` for a zero block."""
        b = self._impl.block(i, j)
        return None if b is None else _Wrapped(self._domains[j], self._ranges[i], b)

    def apply(self, x: MultiForm | Form, y: MultiForm | Form) -> None:
        """Compute :math:`y = A x` (on forms only for a one-by-one block operator)."""
        if isinstance(x, Form):
            _require_one(self, "apply")
            self.as_operator().apply(x, y)
            return
        self._impl.apply(x._impl, y._impl)

    def __call__(self, x: MultiForm | Form) -> MultiForm | Form:
        if isinstance(x, Form):
            _require_one(self, "__call__")
            return self.as_operator()(x)
        y = self._ranges.zeros()
        self.apply(x, y)
        return y

    def apply_transpose(self, y: MultiForm | Form, x: MultiForm | Form) -> None:
        """Algebraic transpose :math:`x = A^T y`, matrix-free."""
        if isinstance(y, Form):
            _require_one(self, "apply_transpose")
            self.as_operator().apply_transpose(y, x)
            return
        self._impl.apply_transpose(y._impl, x._impl)

    @property
    def T(self) -> MultiOperator:
        """The transpose, whose block :math:`(j, i)` is the transpose of block :math:`(i, j)`."""
        return MultiOperator._from_impl(self._ranges, self._domains, _core.multi_transpose(self._impl))

    def pairing_adjoint(self) -> MultiOperator:
        """The adjoint under the sum of the components' duality pairings.

        Block :math:`(j, i)` is the pairing adjoint of block :math:`(i, j)`;
        maps ``ranges.dual_space()`` to ``domains.dual_space()``.
        """
        return MultiOperator._from_impl(self._ranges.dual_space(), self._domains.dual_space(),
                                        self._impl.pairing_adjoint())

    def shell(self):
        """A matrix-free ``petsc4py.PETSc.Mat`` on the monolithic vectors."""
        return self._impl.shell()

    def assemble(self, mat_type: str = "nest"):
        """An assembled ``petsc4py.PETSc.Mat``: ``"nest"`` (the default) or a monolithic type such as ``"aijkokkos"``."""
        return self._impl.assemble(mat_type)

    def assemble_transpose(self, mat_type: str = "nest"):
        """The assembled transpose, of the given type."""
        return self._impl.assemble_transpose(mat_type)

    def assemble_into(self, mat) -> None:
        """Refill ``mat``, returned earlier by :meth:`assemble`, with the current coefficients."""
        self._impl.assemble_into(mat)

    @property
    def is_diagonal(self) -> bool:
        """Whether the operator is square and block diagonal with diagonal blocks."""
        return self._impl.is_diagonal()

    @property
    def is_identity(self) -> bool:
        """Whether the operator is the identity on its space."""
        return self._impl.is_identity()

    def as_operator(self) -> LinearOperator:
        """The single block of a 1x1 operator; raises ``TypeError`` otherwise."""
        return _Wrapped(self._domains[0], self._ranges[0], self._impl.as_operator())

    @property
    def name(self) -> str:
        """Name used in error messages."""
        return self._impl.name()

    def __matmul__(self, other: LinearOperator) -> MultiOperator:
        other = MultiOperator._of(other)
        return MultiOperator._from_impl(other._domains, self._ranges, _core.multi_compose(self._impl, other._impl))

    def __add__(self, other: LinearOperator) -> MultiOperator:
        other = MultiOperator._of(other)
        return MultiOperator._from_impl(self._domains, self._ranges, _core.multi_add(self._impl, other._impl))

    def __sub__(self, other: LinearOperator) -> MultiOperator:
        other = MultiOperator._of(other)
        return MultiOperator._from_impl(self._domains, self._ranges, _core.multi_subtract(self._impl, other._impl))

    def __rmul__(self, a: float) -> MultiOperator:
        return MultiOperator._from_impl(self._domains, self._ranges, _core.multi_scale(a, self._impl))

    def __neg__(self) -> MultiOperator:
        return (-1.0) * self


def block_diag(ops: list[LinearOperator]) -> MultiOperator:
    """The block diagonal operator with the given diagonal blocks.

    See :cpp:func:`declib::block_diag`.
    """
    impl = _core.block_diag([A._impl for A in ops])
    return MultiOperator._from_impl(MultiFormSpace._from_impl([A.domain for A in ops], impl.domains()),
                                    MultiFormSpace._from_impl([A.range for A in ops], impl.ranges()), impl)


def boundary_projection(space: FormSpace, regions: list[BoundaryRegion]) -> LinearOperator:
    """The diagonal projection that zeroes the degrees of freedom of ``space`` on ``regions``.

    Its range is the relative cochain space of the cochains that vanish on
    the regions. Mirror of :cpp:func:`declib::boundary_projection`.

    Parameters
    ----------
    space : FormSpace
        Space hosted on the primal complex.
    regions : list of declib.forms.BoundaryRegion
        Boundary regions; an empty list gives the identity.

    Raises
    ------
    TypeError
        If ``space`` is hosted on the dual complex or a region is invalid for it.
    """
    return _Wrapped(space, space, _core.boundary_projection(space._impl, [r._impl for r in regions]))
