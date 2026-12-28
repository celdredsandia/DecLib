"""Linear and nonlinear problems and their solution on PETSc ``KSP`` and ``SNES``.

A :class:`LinearProblem` or :class:`NonlinearProblem` holds what to solve
(operator, right-hand side, preconditioner operator, null spaces); a
:class:`LinearSolver` or :class:`NonlinearSolver` holds how (one ``KSP`` or
``SNES``, configured from the options database under its prefix).
"""

from __future__ import annotations

import dataclasses
import enum

from declib import _core
from declib.forms import Form, FormSpace, MultiForm, MultiFormSpace
from declib.operators import LinearOperator, MultiOperator


class NullSpace:
    """A set of vectors spanning the kernel of an operator (or of its transpose).

    Mirror of :cpp:class:`declib::NullSpace`. Build one with
    :meth:`constants` or :meth:`from_forms`; the vectors are copied and
    orthonormalized. :meth:`LinearProblem.set_null_space` attaches it.
    """

    def __init__(self):
        self._impl = _core.NullSpace()
        self._space = None

    @classmethod
    def _make(cls, impl, space) -> NullSpace:
        out = cls.__new__(cls)
        out._impl, out._space = impl, space
        return out

    @classmethod
    def constants(cls, space: FormSpace | MultiFormSpace, component: int | str | None = None) -> NullSpace:
        """The constants of ``space``: ones on 0-forms, the cell measures on :math:`n`-forms.

        For a :class:`~declib.forms.MultiFormSpace`, the constants of
        ``component`` (an index or a name), zero in the other components.
        See :cpp:func:`declib::NullSpace::constants`. Raises ``TypeError``
        unless the degree is 0 or :math:`n`.
        """
        if isinstance(space, MultiFormSpace):
            if component is None:
                raise TypeError("NullSpace.constants: name the component of a multi-form space")
            i = space.index(component) if isinstance(component, str) else component
            return cls._make(_core.NullSpace.constants_multi(space._impl, i), space)
        if component is not None:
            raise TypeError("NullSpace.constants: component applies only to multi-form spaces")
        return cls._make(_core.NullSpace.constants(space._impl), MultiFormSpace([space]))

    @classmethod
    def from_forms(cls, forms: list[Form] | list[MultiForm]) -> NullSpace:
        """The span of ``forms``, all of one space (for instance harmonic forms).

        Raises ``TypeError`` for an empty list, mixed spaces or linearly
        dependent forms.
        """
        forms = list(forms)
        if not forms:
            raise TypeError("NullSpace.from_forms: no forms")
        if isinstance(forms[0], MultiForm):
            return cls._make(_core.NullSpace.from_multi_forms([f._impl for f in forms]), forms[0].space)
        return cls._make(_core.NullSpace.from_forms([f._impl for f in forms]), MultiFormSpace([forms[0].space]))

    def __len__(self) -> int:
        return self._impl.size()

    @property
    def vectors(self) -> list[MultiForm]:
        """The orthonormalized vectors, as multi-forms (one component for a single form space)."""
        return [MultiForm._from_impl(self._space, v) for v in self._impl.vectors()]


def _operator_impl(A: LinearOperator):
    impl = getattr(A, "_impl", None)
    return impl if impl is not None else _core.python_operator(A)


def _set_operator(problem, P, single_setter, multi_setter, what: str) -> None:
    """Pass ``P`` to the single-form or the block setter of a problem's core object.

    A one-by-one :class:`~declib.operators.MultiOperator` stands for its
    block on a single-form problem, and an operator on forms is a
    one-by-one block on a multi-form problem.
    """
    if P is None or not isinstance(P, MultiOperator):
        single_setter(None if P is None else _operator_impl(P))
    elif not problem.is_single:
        multi_setter(P._impl)
    elif P.rows == 1 and P.cols == 1:
        single_setter(P.as_operator()._impl)
    else:
        raise TypeError(f"{what}: {P.name} acts on several components; the problem has one")


class LinearProblem:
    """The data of a linear system :math:`A x = b`: what to solve, not how.

    Mirror of :cpp:class:`declib::LinearProblem`. Boundary conditions come
    from the spaces and forms: essential conditions of the domain spaces
    are imposed by elimination, and natural boundary data of the solution
    form passed to :meth:`LinearSolver.solve` (and the constant part of an
    affine :class:`~declib.composed.ComposedOperator`) move to the
    right-hand side.

    Parameters
    ----------
    A : LinearOperator, MultiOperator, ComposedOperator or NonlinearOperator
        The operator: a :class:`~declib.operators.LinearOperator` on forms
        or a block :class:`~declib.operators.MultiOperator` (either one
        with a :class:`~declib.forms.Form` or a
        :class:`~declib.forms.MultiForm` right-hand side, when the shapes
        agree), a linear or affine
        composed operator, or a :class:`~declib.operators.NonlinearOperator`
        from :meth:`~declib.operators.NonlinearOperator.from_functions`
        declared linear or affine (its exact Jacobian is the matrix; the
        constant part of an affine one moves to the right-hand side).
    b : Form or MultiForm
        The right-hand side, in the range of ``A``; copied (see :attr:`rhs`).
        A composed operator takes a :class:`~declib.forms.Form` when it has
        one argument and one output, otherwise a
        :class:`~declib.forms.MultiForm` of its outputs.
    """

    def __init__(self, A, b: Form | MultiForm):
        from declib.composed import ComposedOperator
        from declib.operators import _CoreNonlinear

        self._refs = (A,)
        if isinstance(A, _CoreNonlinear):
            if isinstance(b, MultiForm):
                self._set(_core.LinearProblem.from_nonlinear(A._impl, b._impl),
                          A.domains if A._multi else MultiFormSpace([A.domain]),
                          A.ranges if A._multi else MultiFormSpace([A.range]), False)
            else:
                self._set(_core.LinearProblem.from_nonlinear_single(A._impl, b._impl), MultiFormSpace([A.domain]),
                          MultiFormSpace([A.range]), True)
        elif isinstance(A, ComposedOperator):
            if isinstance(b, MultiForm):
                impl = _core.LinearProblem.from_composed(A._impl, b._impl)
                self._set(impl, A.domain_space, A.range_space, False)
            else:
                impl = _core.LinearProblem.from_composed_single(A._impl, b._impl)
                self._set(impl, MultiFormSpace([A.domains[0]]), MultiFormSpace([A.range]), True)
        elif isinstance(b, MultiForm):
            A = MultiOperator._of(A)
            self._refs += (A,)
            self._set(_core.LinearProblem.from_multi(A._impl, b._impl), A.domains, A.ranges, False)
        else:
            if isinstance(A, MultiOperator):
                if A.rows != 1 or A.cols != 1:
                    raise TypeError(f"LinearProblem: {A.name} acts on several components; pass a MultiForm right-hand side")
                A = A.as_operator()
                self._refs += (A,)
            impl = _core.LinearProblem.from_operator(_operator_impl(A), b._impl)
            self._set(impl, MultiFormSpace([A.domain]), MultiFormSpace([A.range]), True)

    def _set(self, impl, domain: MultiFormSpace, range: MultiFormSpace, single: bool) -> None:
        # The C++ problem may have built its own multi-form spaces; keep the
        # Python component spaces with its handles.
        self._impl = impl
        self.domain = MultiFormSpace._from_impl(domain.components, impl.domain())
        """Space of the solution (a multi-form space; one component for single-form problems)."""
        self.range = MultiFormSpace._from_impl(range.components, impl.range())
        """Space of the right-hand side."""
        self.is_single = single
        """Whether the solution is a :class:`~declib.forms.Form` (not a multi-form)."""
        self._rhs = None

    @classmethod
    def identity(cls, space: FormSpace | MultiFormSpace) -> LinearProblem:
        """The problem :math:`x = b` on ``space``, for explicit time stepping.

        :meth:`LinearSolver.solve` copies the right-hand side into the
        solution and sets the essential values, without a ``KSP``.
        """
        out = cls.__new__(cls)
        out._refs = ()
        if isinstance(space, MultiFormSpace):
            out._set(_core.LinearProblem.identity_multi(space._impl), space, space, False)
        else:
            W = MultiFormSpace([space])
            out._set(_core.LinearProblem.identity(space._impl), W, W, True)
        return out

    @property
    def is_identity_problem(self) -> bool:
        """Whether this problem came from :meth:`identity`."""
        return self._impl.is_identity_problem()

    @property
    def rhs(self) -> Form | MultiForm:
        """The right-hand side, which may be changed between solves (a view, not a copy)."""
        if self._rhs is None:
            m = MultiForm._from_impl(self.range, self._impl.rhs())
            self._rhs = (m, m[0]) if self.is_single else (m, m)
        return self._rhs[1]

    def set_preconditioner(self, P: LinearOperator | MultiOperator) -> None:
        """Assemble ``P`` for the preconditioner (``Pmat``) instead of :math:`A`.

        Needed with ``matrix_free=True`` for anything but ``-pc_type none``.
        """
        self._refs += (P,)
        _set_operator(self, P, self._impl.set_preconditioner, self._impl.set_preconditioner_multi,
                      "LinearProblem.set_preconditioner")

    def set_null_space(self, kernel: NullSpace, transpose: NullSpace | None = None) -> None:
        """The kernel of :math:`A` and, for a non-symmetric :math:`A`, the kernel of :math:`A^T`.

        The transpose null space makes a singular system consistent: the
        solver removes it from the right-hand side. See
        :cpp:func:`declib::LinearProblem::set_null_space`.
        """
        self._impl.set_null_space(kernel._impl, (transpose or NullSpace())._impl)

    def set_approximate_inverse(self, B: LinearOperator | None) -> None:
        """An approximate inverse :math:`B \\approx A^{-1}`, from the range of the problem to its domain.

        Applied as the preconditioner and never assembled, so it can be a
        solve itself, such as :meth:`declib.operators.HodgeStar.mass_approximate_inverse`. It takes
        the place of the preconditioner matrix; for CG it must be symmetric
        positive definite. ``None`` removes it. Raises ``TypeError`` if it
        does not map the range to the domain. See
        :cpp:func:`declib::LinearProblem::set_approximate_inverse`.
        """
        self._refs += (B,)
        self._impl.set_approximate_inverse(None if B is None else _operator_impl(B))

    def set_schur_preconditioner(self, S: LinearOperator) -> None:
        """The operator assembled to precondition the Schur complement of a two-component system.

        Setting one makes the field split a Schur factorization
        (``-pc_fieldsplit_type schur``; options can still change it); ``S``
        maps the second component to itself. With the exact Schur complement
        :math:`A_{11} - A_{10} A_{00}^{-1} A_{01}` (:func:`schur_complement`)
        the field split converges in one outer iteration. Essential
        conditions of the second component are eliminated from it, and it is
        refilled when it changes. See
        :cpp:func:`declib::LinearProblem::set_schur_preconditioner`.
        """
        self._refs += (S,)
        self._impl.set_schur_preconditioner(_operator_impl(S))


def schur_complement(A: MultiOperator) -> LinearOperator:
    """The Schur complement :math:`A_{11} - A_{10} A_{00}^{-1} A_{01}` of a two-by-two block operator.

    :math:`A_{00}` must be diagonal, so that the result assembles exactly;
    null blocks count as zero, and the result follows later changes of the
    blocks. A Schur complement preconditioner for
    :meth:`LinearProblem.set_schur_preconditioner`, and a builder for
    :meth:`NonlinearProblem.set_schur_preconditioner`. See
    :cpp:func:`declib::schur_complement`.
    """
    from declib.operators import _Wrapped

    return _Wrapped(A.domains[1], A.ranges[1], _core.schur_complement(A._impl))


def _splits(field_splits) -> list[list[str]]:
    return [] if not field_splits else [list(g) for g in field_splits]


class SolverStrategy(enum.Enum):
    """How :class:`LinearSolver` solves; see :cpp:enum:`declib::SolverStrategy`."""

    AUTO = "auto"
    """Copy for an identity operator, pointwise division for a diagonal one, ``KSP`` otherwise."""
    KRYLOV = "krylov"
    """Always a ``KSP``."""


@dataclasses.dataclass(frozen=True)
class SolveResult:
    """What a solve did; see :cpp:struct:`declib::SolveResult`."""

    converged: bool
    """True unless the ``KSP`` diverged."""
    reason: int
    """The ``KSPConvergedReason`` (0 when no ``KSP`` ran)."""
    iterations: int
    """Krylov iterations (0 for the identity and diagonal paths)."""
    residual_norm: float
    """Final residual norm reported by the ``KSP`` (0 when none ran)."""
    used_ksp: bool
    """False for the identity and diagonal paths."""


class LinearSolver:
    """Solves :class:`LinearProblem` instances with one PETSc ``KSP``.

    Mirror of :cpp:class:`declib::LinearSolver`. The ``KSP`` is configured
    from the options database under ``prefix``, so ``-ksp_type``,
    ``-pc_type``, monitors and ``-ksp_view`` work. The matrix is assembled
    when the problem is set and reassembled when the operator changes (a
    frozen form or a parameter changed). Block systems use ``MATNEST`` and
    ``PCFIELDSPLIT`` with one split per component, named after the
    components, so ``-fieldsplit_<name>_pc_type`` works.

    Parameters
    ----------
    comm : mpi4py.MPI.Comm or petsc4py.PETSc.Comm, optional
        The communicator of the problems; the default is ``PETSC_COMM_WORLD``.
    prefix : str
        Options prefix of the ``KSP`` (and of ``-<prefix>declib_mat_type``).
    rtol, atol : float
        Relative and absolute tolerances.
    max_it : int
        Maximum number of iterations.
    matrix_free : bool
        Use the operator's shell as ``Amat``; the preconditioner operator (or
        the operator) is assembled as ``Pmat``.
    strategy : SolverStrategy
        :attr:`SolverStrategy.AUTO` skips the ``KSP`` for identity and
        diagonal operators.
    throw_on_divergence : bool
        Raise ``RuntimeError`` when the ``KSP`` diverges; otherwise report it in
        the :class:`SolveResult`.
    initial_guess_nonzero : bool
        Start the iteration from the solution form's values.
    essential_conditions : bool
        Impose the essential conditions of the domain spaces.
    mat_type : str
        Matrix type; empty for ``aijkokkos`` (single forms) or ``nest`` (block
        systems), unless ``-<prefix>declib_mat_type`` is set.
    field_splits : list of list of str, optional
        Groups of component names, one outer split each (named after its
        components joined by ``_``); a group of several components is split
        again inside, one split per component, so that
        ``-fieldsplit_u_p_fieldsplit_u_pc_type`` works. Every component in
        exactly one group; by default one split per component. See
        :cpp:member:`declib::LinearSolverOptions::field_splits`.
    """

    def __init__(self, comm=None, prefix: str = "", rtol: float = 1e-10, atol: float = 1e-50,
                 max_it: int = 10000, matrix_free: bool = False, strategy: SolverStrategy = SolverStrategy.AUTO,
                 throw_on_divergence: bool = True, initial_guess_nonzero: bool = False,
                 essential_conditions: bool = True, mat_type: str = "", field_splits=None):
        self._impl = _core.LinearSolver(comm, prefix, rtol, atol, max_it, matrix_free, SolverStrategy(strategy).value,
                                        throw_on_divergence, initial_guess_nonzero, essential_conditions, mat_type,
                                        _splits(field_splits))
        self._problem = None

    @property
    def problem(self) -> LinearProblem | None:
        """The problem; setting it assembles the matrix and configures the ``KSP``."""
        return self._problem

    @problem.setter
    def problem(self, problem: LinearProblem) -> None:
        self._impl.set_problem(problem._impl)
        self._problem = problem

    @property
    def ksp(self):
        """The ``petsc4py.PETSc.KSP``, or ``None`` before a problem is set and on the identity and diagonal paths."""
        return self._impl.ksp()

    def solve(self, x: Form | MultiForm, b: Form | MultiForm | None = None) -> SolveResult:
        """Solve into ``x``, with the problem's right-hand side or with ``b``.

        ``x`` provides the natural boundary data (and the initial guess with
        ``initial_guess_nonzero``) and receives the solution, including the
        prescribed essential values.
        """
        if self._problem is None:
            raise RuntimeError("LinearSolver.solve: no problem set")
        multi = isinstance(x, MultiForm)
        if b is None:
            r = self._impl.solve_multi(x._impl) if multi else self._impl.solve(x._impl)
        else:
            r = self._impl.solve_rhs_multi(b._impl, x._impl) if multi else self._impl.solve_rhs(b._impl, x._impl)
        return SolveResult(**r)

    def solve_transpose(self, x: Form | MultiForm, b: Form | MultiForm) -> SolveResult:
        """Solve :math:`A^T x = b` with the problem's operator and preconditioner.

        With essential conditions, the transpose of the eliminated system:
        ``b`` is read off the constrained values and ``x`` is zero there.
        The null spaces swap roles. See
        :cpp:func:`declib::LinearSolver::solve_transpose`.
        """
        if self._problem is None:
            raise RuntimeError("LinearSolver.solve_transpose: no problem set")
        if isinstance(x, MultiForm):
            return SolveResult(**self._impl.solve_transpose_multi(b._impl, x._impl))
        return SolveResult(**self._impl.solve_transpose(b._impl, x._impl))


class JacobianMode(enum.Enum):
    """Which matrices :class:`NonlinearSolver` gives the ``SNES``; see :cpp:enum:`declib::JacobianMode`."""

    AUTO = "auto"
    """Exact when every node of :math:`F` has an exact derivative, finite differences otherwise."""
    EXACT = "exact"
    """The exact Jacobian, assembled, for both ``Amat`` and ``Pmat`` (Newton)."""
    EXACT_MATRIX_FREE = "exact_matrix_free"
    """The exact Jacobian matrix-free as ``Amat``; the approximate Jacobian assembled as ``Pmat``."""
    FINITE_DIFFERENCE = "finite_difference"
    """Finite differences of the residual as ``Amat``; the approximate Jacobian assembled as ``Pmat`` (Jacobian-free Newton–Krylov)."""
    APPROXIMATE = "approximate"
    """The approximate Jacobian, assembled, for both (Picard or quasi-Newton)."""
    PIECEWISE = "piecewise"
    """The exact Jacobian where there is one, else the derivative of the active branch, assembled, for both
    (Newton on piecewise-smooth residuals: WENO-Z, limiters, upwind sides)."""


class NonlinearProblem:
    """The data of a nonlinear system :math:`R(x) = \\sigma S x + \\tau F(x) - b = 0`.

    Mirror of :cpp:class:`declib::NonlinearProblem`. :math:`S` is the
    identity unless :meth:`set_shift_operator` gives another operator;
    :math:`\\sigma`, :math:`\\tau` and :attr:`rhs` may change between
    solves, so one problem serves every step of a time integrator.
    Essential conditions of the domain spaces fix those values of the
    solution, and the natural boundary data of the solution form passed to
    :meth:`NonlinearSolver.solve` are read by every residual evaluation.

    Parameters
    ----------
    F : ComposedOperator, NonlinearOperator or LinearOperator
        The operator; Python subclasses of :class:`~declib.operators.NonlinearOperator`
        and :class:`~declib.operators.LinearOperator` work (called back from C++),
        and :meth:`~declib.operators.NonlinearOperator.from_functions` gives
        a map on forms or multi-forms by its action.
    b : Form or MultiForm
        The right-hand side, copied (see :attr:`rhs`): a
        :class:`~declib.forms.MultiForm` of the outputs of a composed
        operator with several arguments or outputs, a
        :class:`~declib.forms.Form` otherwise.
    """

    def __init__(self, F, b: Form | MultiForm):
        from declib.composed import ComposedOperator, Expr
        from declib.operators import _CoreNonlinear

        self._refs = [F]
        if isinstance(F, _CoreNonlinear):
            self.op = F
            if isinstance(b, MultiForm):
                self._impl = _core.NonlinearProblem.from_nonlinear(F._impl, b._impl)
                self.is_single = False
            else:
                self._impl = _core.NonlinearProblem.from_nonlinear_single(F._impl, b._impl)
                self.is_single = True
            comps_d = F.domains.components if F._multi else (F.domain,)
            comps_r = F.ranges.components if F._multi else (F.range,)
            self.domain = MultiFormSpace._from_impl(comps_d, self._impl.domain())
            self.range = MultiFormSpace._from_impl(comps_r, self._impl.range())
            self._rhs = None
            return
        if not isinstance(F, ComposedOperator):
            x = Expr.argument(F.domain, "x")
            F = ComposedOperator(F(x), [x], getattr(F, "name", type(F).__name__))
            self._refs.append(F)
        self.op = F
        """The operator as a :class:`~declib.composed.ComposedOperator`, or the operator from :meth:`~declib.operators.NonlinearOperator.from_functions` given."""
        if isinstance(b, MultiForm):
            self._impl = _core.NonlinearProblem.from_composed(F._impl, b._impl)
            self.is_single = False
        else:
            self._impl = _core.NonlinearProblem.from_composed_single(F._impl, b._impl)
            self.is_single = True
        self.domain = MultiFormSpace._from_impl(F.domains, self._impl.domain())
        """Space of the solution."""
        self.range = MultiFormSpace._from_impl(F.ranges, self._impl.range())
        """Space of the residual."""
        self._rhs = None

    @property
    def rhs(self) -> Form | MultiForm:
        """The right-hand side :math:`b`, which may be changed between solves (a view, not a copy)."""
        if self._rhs is None:
            m = MultiForm._from_impl(self.range, self._impl.rhs())
            self._rhs = m[0] if self.is_single else m
        return self._rhs

    @property
    def sigma(self) -> float:
        """:math:`\\sigma`, the coefficient of :math:`S x`."""
        return self._impl.sigma()

    @property
    def tau(self) -> float:
        """:math:`\\tau`, the coefficient of :math:`F(x)`."""
        return self._impl.tau()

    def set_coefficients(self, sigma: float, tau: float) -> None:
        """Set :math:`\\sigma` and :math:`\\tau`; see :cpp:func:`declib::NonlinearProblem::set_coefficients`."""
        self._impl.set_coefficients(sigma, tau)

    def set_shift_operator(self, S: LinearOperator | MultiOperator | None) -> None:
        """The shift operator :math:`S` (``None``: the identity), mapping the domain to the range."""
        self._refs.append(S)
        _set_operator(self, S, self._impl.set_shift_operator, self._impl.set_shift_operator_multi,
                      "NonlinearProblem.set_shift_operator")

    @property
    def jacobian_mode(self) -> JacobianMode:
        """How the solver uses the Jacobian; setting an exact mode raises ``TypeError`` when :math:`F` has no exact Jacobian."""
        return JacobianMode(self._impl.jacobian_mode())

    @jacobian_mode.setter
    def jacobian_mode(self, mode: JacobianMode) -> None:
        self._impl.set_jacobian(JacobianMode(mode).value)

    @property
    def resolved_jacobian_mode(self) -> JacobianMode:
        """The mode :attr:`JacobianMode.AUTO` stands for: exact or finite differences."""
        return JacobianMode(self._impl.resolved_jacobian_mode())

    def set_preconditioner(self, P: LinearOperator | MultiOperator | None) -> None:
        """A linear operator assembled as ``Pmat`` in place of the Jacobian (it does not follow the iterate)."""
        self._refs.append(P)
        _set_operator(self, P, self._impl.set_preconditioner, self._impl.set_preconditioner_multi,
                      "NonlinearProblem.set_preconditioner")

    def set_null_space(self, kernel: NullSpace, transpose: NullSpace | None = None) -> None:
        """The kernel of the Jacobian and of its transpose, as :meth:`LinearProblem.set_null_space`."""
        self._impl.set_null_space(kernel._impl, (transpose or NullSpace())._impl)

    def set_preconditioner_builder(self, build) -> None:
        """A preconditioner operator that follows the Newton iterate.

        ``build(x)`` is called once with the solver's linearization point (a
        :class:`~declib.forms.Form` for a single-form problem, a
        :class:`~declib.forms.MultiForm` otherwise) and returns a
        :class:`~declib.operators.LinearOperator` or
        :class:`~declib.operators.MultiOperator` that holds ``x`` by
        reference (a Jacobian or a frozen form of it); it is assembled as
        ``Pmat`` and refilled at every Newton step. Replaces a fixed
        preconditioner; ``None`` removes it. See
        :cpp:func:`declib::NonlinearProblem::set_preconditioner_builder`.
        """
        if build is None:
            self._impl.set_preconditioner_builder(None)
            return

        def call(x_impl):
            x = MultiForm._from_impl(self.domain, x_impl)
            P = build(x[0] if self.is_single else x)
            if P is None:
                return None
            self._refs.append(P)
            return P._impl if isinstance(P, MultiOperator) else P

        self._impl.set_preconditioner_builder(call)

    def set_schur_preconditioner(self, build) -> None:
        """The Schur complement preconditioner of a two-component problem, built from the Jacobian.

        ``build(J)`` is called once with the Jacobian
        :class:`~declib.operators.MultiOperator` that the solver assembles as
        ``Pmat``, which follows the Newton iterate, and returns a
        :class:`~declib.operators.LinearOperator` from the second component
        to itself; it is assembled and refilled at every Newton step.
        :func:`schur_complement` is such a builder. Setting one makes the
        field split a Schur factorization (``-pc_fieldsplit_type schur``);
        ``None`` removes it. Raises ``TypeError`` unless the problem has two
        components. See
        :cpp:func:`declib::NonlinearProblem::set_schur_preconditioner`.
        """
        if build is None:
            self._impl.set_schur_preconditioner(None)
            return

        def call(J_impl):
            S = build(MultiOperator._from_impl(self.domain, self.range, J_impl))
            if S is not None:
                self._refs.append(S)
            return S

        self._impl.set_schur_preconditioner(call)

    def _multi(self, x: Form | MultiForm, space: MultiFormSpace) -> MultiForm:
        if isinstance(x, MultiForm):
            return x
        m = space.zeros()
        m[0] = x
        return m

    def residual(self, x: Form | MultiForm) -> Form | MultiForm:
        """:math:`R(x)`, reading the boundary data of ``x``."""
        r = self.range.zeros()
        self._impl.residual(self._multi(x, self.domain)._impl, r._impl)
        return r[0] if self.is_single else r

    def jacobian(self, x: MultiForm, kind=None) -> MultiOperator:
        """The Jacobian :math:`\\sigma S + \\tau DF(x)` at the multi-form ``x`` (held by reference).

        ``kind`` is a :class:`~declib.composed.Linearization`, exact by default.
        """
        from declib.composed import Linearization

        kind = Linearization.EXACT if kind is None else kind
        return MultiOperator._from_impl(self.domain, self.range, self._impl.jacobian(x._impl, kind.value))


@dataclasses.dataclass(frozen=True)
class NonlinearSolveResult:
    """What a nonlinear solve did; see :cpp:struct:`declib::NonlinearSolveResult`."""

    converged: bool
    """True unless the ``SNES`` diverged."""
    reason: int
    """The ``SNESConvergedReason``."""
    iterations: int
    """Newton (or Picard) iterations."""
    linear_iterations: int
    """Krylov iterations over all of them."""
    residual_norm: float
    """Final residual norm."""
    rejected_steps: int = 0
    """Anderson mixes that the step check rejected (:attr:`AndersonOptions.admissible`)."""


@dataclasses.dataclass
class AndersonOptions:
    """The safeguarded Anderson iteration of :class:`NonlinearSolver`; mirror of :cpp:struct:`declib::AndersonOptions`.

    Type-II Anderson mixing of the plain steps :math:`x - \\beta F(x)` over
    the last ``depth`` differences, in the least-squares norm with diagonal
    ``weights``. ``admissible(x)`` sees each mixed iterate (a
    :class:`~declib.forms.MultiForm` view, valid during the call) before the
    residual is evaluated there; a rejected mix is replaced by the plain
    step. With ``finish_with_update`` the solution is the plain step of the
    last iterate.
    """

    depth: int = 0
    """Differences kept; 0 leaves the ``SNES`` to PETSc."""
    damping: float = 1.0
    """:math:`\\beta`."""
    delay: int = 0
    """Plain steps before the first mix."""
    finish_with_update: bool = False
    """End with a plain step from the last iterate."""
    weights: MultiForm | None = None
    """Diagonal weights of the least-squares norm, read at every step (``None``: Euclidean)."""
    admissible: object = None
    """The step check, ``admissible(x) -> bool`` (``None``: every mix is kept)."""


class NonlinearSolver:
    """Solves :class:`NonlinearProblem` instances with one PETSc ``SNES``.

    Mirror of :cpp:class:`declib::NonlinearSolver`. The ``SNES`` and its
    ``KSP`` are configured from the options database under ``prefix``, so
    ``-snes_type``, line searches, ``-snes_monitor``,
    ``-snes_mf_operator`` and ``-snes_test_jacobian`` work. Block systems
    get ``PCFIELDSPLIT`` with splits named after the components.

    Parameters
    ----------
    comm : mpi4py.MPI.Comm or petsc4py.PETSc.Comm, optional
        The communicator; the default is ``PETSC_COMM_WORLD``.
    prefix : str
        Options prefix of the ``SNES``.
    rtol, atol, stol : float
        Relative and absolute residual tolerances, and the step tolerance.
    max_it : int
        Maximum number of nonlinear iterations.
    linear_rtol : float
        Relative tolerance of the ``KSP``; 0 keeps PETSc's default.
    throw_on_divergence : bool
        Raise ``RuntimeError`` when the ``SNES`` diverges; otherwise report it
        in the :class:`NonlinearSolveResult`.
    essential_conditions : bool
        Impose the essential conditions of the domain spaces.
    mat_type : str
        Matrix type, as for :class:`LinearSolver`.
    field_splits : list of list of str, optional
        Groups of components for the field split, as for :class:`LinearSolver`.
    anderson : AndersonOptions, optional
        With a positive depth, the safeguarded Anderson iteration instead of
        the ``SNES`` type.
    """

    def __init__(self, comm=None, prefix: str = "", rtol: float = 1e-8, atol: float = 1e-50, stol: float = 1e-8,
                 max_it: int = 50, linear_rtol: float = 0.0, throw_on_divergence: bool = True,
                 essential_conditions: bool = True, mat_type: str = "", field_splits=None,
                 anderson: AndersonOptions | None = None):
        a = anderson or AndersonOptions()
        self._anderson = a
        # The step check needs the problem's domain; a holder, not self, so the extension holds no cycle.
        self._domain = domain = [None]
        check = None
        if a.admissible is not None:
            def check(impl):
                return bool(a.admissible(MultiForm._from_impl(domain[0], impl)))
        self._impl = _core.NonlinearSolver(comm, prefix, rtol, atol, stol, max_it, linear_rtol, throw_on_divergence,
                                           essential_conditions, mat_type, _splits(field_splits), a.depth, a.damping,
                                           a.delay, a.finish_with_update,
                                           None if a.weights is None else a.weights._impl, check)
        self._problem = None

    @property
    def problem(self) -> NonlinearProblem | None:
        """The problem; setting it builds the Jacobian matrices and configures the ``SNES``."""
        return self._problem

    @problem.setter
    def problem(self, problem: NonlinearProblem) -> None:
        self.set_problem(problem)

    def set_problem(self, problem: NonlinearProblem, point: Form | MultiForm | None = None) -> None:
        """Set the problem; the first Jacobian matrices are assembled at ``point`` (a state of the domain),
        or at zero when it is ``None``. Give a point when the Jacobian is not defined at zero."""
        self._impl.set_problem(problem._impl, None if point is None else point._impl)
        self._problem = problem
        self._domain[0] = problem.domain

    @property
    def snes(self):
        """The ``petsc4py.PETSc.SNES``, or ``None`` before a problem is set."""
        return self._impl.snes()

    @property
    def ksp(self):
        """The ``petsc4py.PETSc.KSP`` of the ``SNES``, or ``None`` before a problem is set."""
        return self._impl.ksp()

    def solve(self, x: Form | MultiForm) -> NonlinearSolveResult:
        """Solve, starting from ``x``, which receives the solution and provides the natural boundary data."""
        if self._problem is None:
            raise RuntimeError("NonlinearSolver.solve: no problem set")
        r = self._impl.solve_multi(x._impl) if isinstance(x, MultiForm) else self._impl.solve(x._impl)
        return NonlinearSolveResult(**r)


class EigenProblemType(enum.Enum):
    """Whether an eigenvalue problem is symmetric; see :cpp:enum:`declib::EigenProblemType`."""

    HERMITIAN = "hermitian"
    """Symmetric :math:`A` and :math:`B`, with :math:`B` positive (semi-)definite, so real eigenvalues."""
    NON_HERMITIAN = "non_hermitian"
    """Any other problem, with complex eigenvalues in conjugate pairs."""


class EigenProblem:
    """An eigenvalue problem :math:`A x = \\lambda x` or :math:`A x = \\lambda B x`: what to solve, not how.

    Mirror of :cpp:class:`declib::EigenProblem`. ``A`` and ``B`` are
    operators on forms or block :class:`~declib.operators.MultiOperator`
    instances with the same domain, and ranges of the same sizes as the
    domain. Essential conditions of the domain spaces are homogeneous: the
    solver restricts both matrices to the free values. When ``B`` vanishes on
    some components (:attr:`constraint_components`, as the flux of a mixed
    Hodge Laplacian), the solver works on the other components, where the
    pencil's infinite eigenvalues never appear.

    Parameters
    ----------
    A : LinearOperator or MultiOperator
        The operator.
    B : LinearOperator or MultiOperator, optional
        The mass operator; ``None`` for a standard problem.
    type : EigenProblemType
        :attr:`EigenProblemType.HERMITIAN` (the default) or
        :attr:`EigenProblemType.NON_HERMITIAN`.
    """

    def __init__(self, A, B=None, type: EigenProblemType = EigenProblemType.HERMITIAN):
        hermitian = EigenProblemType(type) is EigenProblemType.HERMITIAN
        self._refs = (A, B)
        if isinstance(A, MultiOperator) or isinstance(B, MultiOperator):
            A_m = A if isinstance(A, MultiOperator) else MultiOperator([[A]])
            B_m = None if B is None else (B if isinstance(B, MultiOperator) else MultiOperator([[B]]))
            self._impl = _core.EigenProblem.create_multi(A_m._impl, None if B_m is None else B_m._impl, hermitian)
            self._space = A_m.domains
            self._single = False
        else:
            self._impl = _core.EigenProblem.create(_operator_impl(A), None if B is None else _operator_impl(B),
                                                   hermitian)
            self._space = MultiFormSpace([A.domain])
            self._single = True
        self._type = EigenProblemType(type)

    @property
    def space(self) -> MultiFormSpace:
        """The space of the eigenvectors (one component for a problem on forms)."""
        return self._space

    @property
    def is_single(self) -> bool:
        """True when ``A`` acts on forms: eigenvectors are :class:`~declib.forms.Form` instances."""
        return self._single

    @property
    def type(self) -> EigenProblemType:
        """The type given to the constructor."""
        return self._type

    @property
    def constraint_components(self) -> list[int]:
        """The components on which ``B`` vanishes (empty for a standard problem or a definite ``B``)."""
        return list(self._impl.constraint_components())

    @property
    def is_mixed(self) -> bool:
        """True when :attr:`constraint_components` is not empty."""
        return self._impl.is_mixed()


@dataclasses.dataclass(frozen=True)
class EigenResult:
    """What an eigensolve found; see :cpp:struct:`declib::EigenResult`."""

    eigenvalues: list
    """Real parts, nearest the target first (increasing when the target is below the spectrum)."""
    imaginary: list
    """Imaginary parts (zero for Hermitian problems)."""
    size: int
    """Free values of the problem (after the essential conditions)."""
    solver_size: int
    """Size of the problem SLEPc solved (the values where ``B`` is nonzero for a mixed pencil)."""
    converged: int
    """Converged pairs of the last solve."""
    iterations: int
    """Eigensolver iterations (restarts), over all solves."""
    attempts: int
    """Solves with growing numbers of pairs."""
    mixed: bool
    """True when the mixed-pencil route ran."""


class EigenSolver:
    """Solves :class:`EigenProblem` instances with a SLEPc ``EPS``.

    Mirror of :cpp:class:`declib::EigenSolver`: the eigenpairs nearest
    ``target``, by shift-and-invert with a direct factorization of
    :math:`A - \\sigma B` (MUMPS when PETSc has it), configured from the
    options database under ``prefix`` (the factorization under
    ``<prefix>st_``). Eigenvectors of Hermitian problems are normalized in
    the :math:`B` inner product. :meth:`available` tells whether DecLib++
    was built with SLEPc.

    Parameters
    ----------
    comm : mpi4py.MPI.Comm or petsc4py.PETSc.Comm, optional
        The communicator of the problems; the default is ``PETSC_COMM_WORLD``.
    count : int
        Number of wanted eigenpairs.
    target : float
        The shift: the eigenvalues nearest it are wanted. Below the spectrum,
        they are the smallest (``-1`` for a Hodge Laplacian).
    prefix : str
        Options prefix of the ``EPS``.
    tol : float
        Tolerance of the eigensolver.
    max_it : int
        Maximum number of restarts of the eigensolver.
    complete_eigenspaces : bool
        Also return the further pairs as near the target as the last wanted one.
    check_multiplicity : bool
        For Hermitian problems, check with a deflated second solve that no
        copy of a repeated eigenvalue was missed, and solve again with more
        pairs if one was.
    max_attempts : int
        Solves with growing numbers of pairs.
    multiplicity_tol : float
        Relative distance under which two eigenvalues count as one.
    check_symmetry : bool
        Raise ``TypeError`` when a Hermitian problem's matrices are not symmetric.
    throw_if_not_converged : bool
        Raise ``RuntimeError`` when fewer than ``count`` pairs converge.
    essential_conditions : bool
        Restrict to the values that the essential conditions leave free.
    which : {"nearest-target", "largest-real"}
        Which eigenvalues: those nearest ``target``, or those with the
        largest real part (growth rates), largest first.
    dense_size : int
        ``"largest-real"``, non-Hermitian: the largest problem solved with
        LAPACK; larger ones use :math:`e^{\\tau A}`.
    time : float
        The time :math:`\\tau` of that exponential; 0 for :math:`30 / \\|A\\|`.
    """

    def __init__(self, comm=None, count: int = 1, target: float = 0.0, prefix: str = "", tol: float = 1e-11,
                 max_it: int = 1000, complete_eigenspaces: bool = True, check_multiplicity: bool = True,
                 max_attempts: int = 4, multiplicity_tol: float = 1e-8, check_symmetry: bool = True,
                 throw_if_not_converged: bool = True, essential_conditions: bool = True,
                 which: str = "nearest-target", dense_size: int = 1500, time: float = 0.0):
        self._impl = _core.EigenSolver(comm, count, target, prefix, tol, max_it, complete_eigenspaces,
                                       check_multiplicity, max_attempts, multiplicity_tol, check_symmetry,
                                       throw_if_not_converged, essential_conditions, which, dense_size, time)
        self._problem = None

    @staticmethod
    def available() -> bool:
        """True when DecLib++ was built with SLEPc."""
        return _core.EigenSolver.available()

    @property
    def problem(self) -> EigenProblem | None:
        """The problem; setting it assembles and restricts the matrices."""
        return self._problem

    @problem.setter
    def problem(self, problem: EigenProblem) -> None:
        self._impl.set_problem(problem._impl)
        self._problem = problem

    def solve(self) -> EigenResult:
        """Find the wanted eigenpairs."""
        if self._problem is None:
            raise RuntimeError("EigenSolver.solve: no problem set")
        return EigenResult(**self._impl.solve())

    @property
    def result(self) -> EigenResult:
        """The result of the last :meth:`solve`."""
        return EigenResult(**self._impl.result())

    @property
    def eigenvalues(self) -> list:
        """The eigenvalues of the last :meth:`solve`: floats, or complex numbers when any has an imaginary part."""
        r = self._impl.result()
        if any(b != 0 for b in r["imaginary"]):
            return [complex(a, b) for a, b in zip(r["eigenvalues"], r["imaginary"])]
        return list(r["eigenvalues"])

    def eigenvector(self, i: int, imaginary: bool = False):
        """Eigenvector ``i``, zero on the values fixed by essential conditions.

        A :class:`~declib.forms.Form` for a problem on forms, otherwise a
        :class:`~declib.forms.MultiForm`; with ``imaginary``, the pair
        ``(real part, imaginary part)``.
        """
        if self._problem is None:
            raise RuntimeError("EigenSolver.eigenvector: no problem set")
        space = self._problem.space
        if self._problem.is_single:
            re = space[0].zeros()
            im = re.space.zeros() if imaginary else None
            self._impl.eigenvector(i, re._impl, None if im is None else im._impl)
        else:
            re = space.zeros()
            im = space.zeros() if imaginary else None
            self._impl.eigenvector_multi(i, re._impl, None if im is None else im._impl)
        return (re, im) if imaginary else re
