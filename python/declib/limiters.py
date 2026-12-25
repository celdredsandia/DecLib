r"""Bounds for densities that move by face fluxes inside a time step.

A density :math:`a` carried with the mass :math:`h` by one mass flux :math:`F` (integrated over the step),
:math:`h_1 = h_0 - \tilde d F` and :math:`a_1 = a_0 - \tilde d (\sigma F)`, keeps
:math:`c_{\min} h_1 \le a_1 \le c_{\max} h_1` with the face ratio
:math:`\sigma = c_{up} + \theta (\sigma^H - c_{up})`, where :math:`c_{up}` is the ratio of the cell the flux
leaves (:class:`FaceValue`), the outflow of :math:`F` is at most what each cell holds
(:meth:`FluxLimiter.outflow`), the bounds enclose the ratios of a cell and its neighbours
(:class:`NeighbourExtremum`), and :math:`\theta` comes from :meth:`FluxLimiter.factors`.

:class:`LimitedFlux` does the whole for two given fluxes of a density: a high-order flux limited so that a step of
a given size keeps the density within the range of its neighbours.

Examples
--------
One step that keeps the ratio within the range of its neighbours:

.. code-block:: python

    limiter = dl.FluxLimiter(h0.space)
    c_up = dl.FaceValue(h0.space)(c0, F)
    theta = limiter.factors(low, A, lower=lower, upper=upper)

The same with a source in the cells, which takes its part of what each cell holds, in a graph:

.. code-block:: python

    r = limiter.limit(low, A, lower=zero, losses=dt * evaporation)
    cloud = low - d(r.flux) - r.losses

A step of a density with an upwind and a WENO flux, in a graph:

.. code-block:: python

    limited = dl.LimitedFlux(V)
    step = a - dt * d(limited(a, upwind(X, a), weno(X, a), dt))
"""

from __future__ import annotations

import enum
import math
from typing import NamedTuple

from declib import _core
from declib.forms import Form, FormSpace, GlobalSpace
from declib.operators import RatioBounds, RatioNeighbourhood
from declib.stencil import StencilOperator

__all__ = ["DonorCellFlux", "Extremum", "FaceReconstruction", "FaceValue", "FluxLimiter", "LimitedExchange", "LimitedFlux",
           "NeighbourExtremum"]


def _node(impl, space: FormSpace, refs: tuple, inputs):
    """The expression of a C++ node that keeps ``refs`` alive, and what ``inputs`` keep alive."""
    from declib.composed import Expr

    for e in inputs:
        refs += e._refs
    return Expr._make(impl, space, refs)


class FaceReconstruction(enum.Enum):
    """The face values of :class:`FaceValue`. Mirror of :cpp:enum:`declib::FaceReconstruction`."""

    CENTERED = "centered"
    """The mean of the two cells."""
    UPWIND = "upwind"
    """The cell the flux comes from (first order)."""
    WENO = "weno"
    """Jiang-Shu WENO of order 3 or 5 along the line of cells across the face, biased to the side the flux
    comes from."""


class Extremum(enum.Enum):
    """The extremum of :class:`NeighbourExtremum`. Mirror of :cpp:enum:`declib::Extremum`."""

    MINIMUM = "minimum"
    """The smallest value."""
    MAXIMUM = "maximum"
    """The largest value."""


class FaceValue(StencilOperator):
    r"""The values of cells reconstructed at their faces, on the side the flux comes from.

    Mirror of :cpp:class:`declib::FaceValue`. ``FaceValue(V)(c, F)`` takes one value per cell in the layout of the
    densities ``V`` and a flux (a twisted :math:`(n-1)`-form, of which only the signs are read), and returns one
    value per face, or the node of an expression graph for :class:`~declib.composed.Expr` inputs. A face in a
    wall takes the value of its cell; WENO falls back to a lower order and then to the mean next to walls.

    Parameters
    ----------
    density : FormSpace
        Scalar twisted :math:`n`-forms of a structured grid.
    reconstruction : FaceReconstruction, default FaceReconstruction.UPWIND
        The reconstruction.
    weno_order : int, default 5
        3 or 5.
    weno_epsilon : float, default 1e-6
        The epsilon of the WENO smoothness weights.

    Raises
    ------
    TypeError
        For another space or WENO order, or a grid whose stencil is too narrow for WENO.
    """

    def __init__(self, density: FormSpace, reconstruction: FaceReconstruction = FaceReconstruction.UPWIND,
                 weno_order: int = 5, weno_epsilon: float = 1e-6):
        self._impl = _core.face_value(density._impl, reconstruction.value, weno_order, weno_epsilon)
        self.range = density.manifold.space(density.type.degree - 1, density.type.orientation)
        self.inputs = (density, self.range)
        self.coefficients = ()
        self.reconstruction = reconstruction


class NeighbourExtremum(StencilOperator):
    """The smallest or largest value among a cell and the cells that share a face with it.

    Mirror of :cpp:class:`declib::NeighbourExtremum`.

    Parameters
    ----------
    density : FormSpace
        Scalar twisted :math:`n`-forms of a structured grid.
    which : Extremum
        Which extremum.

    Raises
    ------
    TypeError
        For another space.
    """

    def __init__(self, density: FormSpace, which: Extremum):
        self._impl = _core.neighbour_extremum(density._impl, which is Extremum.MAXIMUM)
        self.range = density
        self.inputs = (density,)
        self.coefficients = ()
        self.which = which


class LimitedExchange(NamedTuple):
    r"""The result of :meth:`FluxLimiter.limit`, nodes of an expression graph.

    Mirror of :cpp:struct:`declib::LimitedExchange`.
    """

    flux: object
    r"""The limited fluxes :math:`\theta \odot A`."""
    losses: object
    r"""The limited losses :math:`R^- \odot L`, or None without losses."""
    gains: object
    r"""The limited gains :math:`R^+ \odot G`, or None without gains."""
    theta: object
    r""":math:`\theta`, one number per face."""
    loss_factors: object
    """:math:`R^-`, one number per cell."""
    gain_factors: object
    """:math:`R^+`, one number per cell."""


class FluxLimiter:
    r"""The flux limiter of Zalesak: factors for face fluxes that keep a density between two bounds.

    Mirror of :cpp:class:`declib::FluxLimiter`.

    Parameters
    ----------
    density : FormSpace
        Scalar twisted :math:`n`-forms of a structured grid.

    Raises
    ------
    TypeError
        For another space.
    """

    def __init__(self, density: FormSpace):
        self._impl = _core.FluxLimiter(density._impl)
        self.densities = density
        self.fluxes = density.manifold.space(density.type.degree - 1, density.type.orientation)

    def factors(self, state, A, lower=None, upper=None, largest=None):
        r"""One factor :math:`\theta \in [0, 1]` per face with
        :math:`lower \le state - \tilde d (\theta A) \le upper`.

        The arguments are all forms, or all expressions: then the result is a node of their graph, with the
        derivatives of the active branch in every input.

        Parameters
        ----------
        state : Form or ~declib.composed.Expr
            The density without the fluxes, within the bounds.
        A : Form or ~declib.composed.Expr
            The fluxes, a twisted :math:`(n-1)`-form.
        lower, upper : Form or ~declib.composed.Expr, optional
            The bounds, densities; none where left out.
        largest : Form or ~declib.composed.Expr, optional
            The largest factors allowed (default 1).
        """
        def impl(x):
            return None if x is None else x._impl

        if not isinstance(state, Form):
            node = self._impl.factors_node(state._impl, impl(lower), impl(upper), A._impl, impl(largest))
            return _node(node, self.fluxes, (self,), [e for e in (state, A, lower, upper, largest) if e is not None])
        theta = self.fluxes.zeros()
        if largest is None:
            theta.fill(1.0)
        else:
            largest.vec.copy(theta.vec)
        self._impl.factors(state._impl, impl(lower), impl(upper), A._impl, theta._impl)
        return theta

    def limit(self, state, A, lower=None, upper=None, losses=None, gains=None, largest=None) -> LimitedExchange:
        r"""Fluxes and cell sources that share what each cell can lose and gain, as nodes of an expression graph.

        With the losses :math:`L \ge 0` and the gains :math:`G \ge 0` of the whole step,
        :math:`lower \le state - \tilde d (\theta A) - R^- L + R^+ G \le upper`: a source counts with the fluxes through
        the faces of its cell, so both are cut by the same share where they ask for more than there is, whatever the step size.

        Parameters
        ----------
        state, A, lower, upper, largest : ~declib.composed.Expr
            As for :meth:`factors`.
        losses, gains : ~declib.composed.Expr, optional
            What each cell loses and gains besides, densities that are not negative. Nothing limits a loss without
            ``lower``, or a gain without ``upper``.

        Returns
        -------
        LimitedExchange
            What may move, and the factors.
        """
        def impl(e):
            return None if e is None else e._impl

        inputs = [e for e in (state, A, lower, upper, losses, gains, largest) if e is not None]
        nodes = self._impl.limit_nodes(state._impl, impl(lower), impl(upper), A._impl, impl(losses), impl(gains), impl(largest))
        spaces = (self.fluxes, self.densities, self.densities, self.fluxes, self.densities, self.densities)
        return LimitedExchange(*(None if e is None else _node(e, V, (self,), inputs) for e, V in zip(nodes, spaces)))

    def outflow(self, F: Form) -> Form:
        """The sum of the fluxes of ``F`` that leave each cell, a density."""
        out = self.densities.zeros()
        self._impl.outflow(F._impl, out._impl)
        return out


class DonorCellFlux:
    r"""The donor-cell flux of a density that a carrier moves, over a step of a fixed number of substeps.

    Mirror of :cpp:class:`declib::DonorCellFlux`. ``DonorCellFlux(V, m)(alpha, dt, G, mu)`` is the node of the flux
    :math:`\hat\sigma \odot G` with the mean :math:`\hat\sigma` over the substeps of the ratio
    :math:`\alpha / \mu` in the cell that :math:`G` leaves. The step with it keeps the ratios within those of the
    cells within ``m`` faces when no substep takes more of the carrier out of a cell than it holds
    (:meth:`substeps_needed`).

    Parameters
    ----------
    density : FormSpace
        Scalar twisted :math:`n`-forms of a structured grid.
    substeps : int, default 1
        The number of substeps, at least 1.

    Raises
    ------
    TypeError
        For another space, and for less than one substep.
    """

    def __init__(self, density: FormSpace, substeps: int = 1):
        self._impl = _core.DonorCellFlux(density._impl, substeps)
        self.densities = density
        self.fluxes = density.manifold.space(density.type.degree - 1, density.type.orientation)
        self.substeps = substeps

    def _node_of(self, make, alpha, dt, carrier_flux, carrier):
        from declib.composed import Expr, ScalarExpr, component

        step = component(dt, 0) if isinstance(dt, Expr) else ScalarExpr._of(dt)
        node = make(alpha._impl, step._impl, carrier_flux._impl, None if carrier is None else carrier._impl)
        return _node(node, self.fluxes, (self,), [e for e in (alpha, step, carrier_flux, carrier) if e is not None])

    def __call__(self, alpha, dt, carrier_flux, carrier=None):
        r"""The flux, a node of an expression graph.

        Parameters
        ----------
        alpha : ~declib.composed.Expr
            The density before the step.
        dt : float, ~declib.composed.ScalarExpr or ~declib.composed.Expr
            The whole step; an expression of a ``GlobalSpace`` of one number is differentiable.
        carrier_flux : ~declib.composed.Expr
            The flux :math:`G` of the carrier.
        carrier : ~declib.composed.Expr, optional
            The carrier :math:`\mu` before the step; the volumes of the cells where left out.
        """
        return self._node_of(self._impl.node, alpha, dt, carrier_flux, carrier)

    def face_value(self, alpha, dt, carrier_flux, carrier=None):
        r"""The mean ratio :math:`\hat\sigma`, one number per face, for the arguments of a call."""
        return self._node_of(self._impl.face_value_node, alpha, dt, carrier_flux, carrier)

    def substeps_needed(self, carrier_flux: Form, dt: float, carrier: Form | None = None) -> int:
        """The smallest number of substeps in each of which no cell gives away more of the carrier than it holds.

        Collective.

        Raises
        ------
        RuntimeError
            If the step takes all of the carrier out of a cell.
        """
        return self._impl.substeps_needed(carrier_flux._impl, dt, None if carrier is None else carrier._impl)


class LimitedFlux:
    r"""A high-order flux limited so that a step keeps a density within local bounds.

    Mirror of :cpp:class:`declib::LimitedFlux`. For a density :math:`\alpha`, a low-order flux :math:`F^L` that
    keeps the bounds (the upwind flux) and an accurate one :math:`F^H`, the limited flux is
    :math:`F = F^L + \theta \odot (F^H - F^L)` with the factors :math:`\theta \in [0, 1]` of :class:`FluxLimiter`
    for the step :math:`\Delta t`. The values :math:`\alpha / |c|` of :math:`\alpha - \Delta t\, d F` then stay in the
    range that each cell and its neighbours had before the step, up to the full Courant number of the upwind flux.

    With a carrier the bounds are those of the ratio to a density :math:`\mu` that its flux :math:`G` moves in the
    same step, :math:`(\alpha - \Delta t\, d F) / (\mu - \Delta t\, d G)`: a tracer with the mass and the mass
    flux, or a plain density with the volume (leave ``carrier`` out) in a flow that compresses it.

    Parameters
    ----------
    density : FormSpace
        Scalar twisted :math:`n`-forms of a structured grid.
    bounds : ~declib.operators.RatioBounds, default ``RatioBounds.LOCAL``
        How the bounds of a cell follow from the values before the step. ``RELAXED`` and ``SMOOTH_EXTREMA`` need a
        topology stencil width of at least 2.
    neighbourhood : ~declib.operators.RatioNeighbourhood, default ``RatioNeighbourhood.STAR``
        The cells that bound a cell, ``STAR`` or ``BLOCK``.
    relaxation : float, default 0.5
        The factor of the widening of ``RELAXED`` and ``SMOOTH_EXTREMA``.
    lower, upper : float, optional
        Bounds of all values, which also cut the local bounds; ``RatioBounds.GLOBAL`` needs one of them.
    low_order_range : bool, default False
        Whether the range also covers the values after the low-order step (Zalesak's bounds): wider, and
        kept in every flow.
    passes : int, default 1
        How often the limiter runs, each time on what the passes before took away.
    prelimit : bool, default False
        Whether to drop the corrections that flatten the low-order update (Zalesak's equation (14)). Needs a
        topology stencil width of at least 2.
    evaluation : str, optional
        ``"compiled"`` or ``"pernode"``, for calls on forms.

    Raises
    ------
    TypeError
        For another space, and for options that do not fit together.
    """

    def __init__(self, density: FormSpace, bounds: RatioBounds = RatioBounds.LOCAL,
                 neighbourhood: RatioNeighbourhood = RatioNeighbourhood.STAR, relaxation: float = 0.5,
                 lower: float = -math.inf, upper: float = math.inf, low_order_range: bool = False,
                 passes: int = 1, prelimit: bool = False, evaluation: str | None = None):
        self._impl = _core.LimitedFlux(density._impl, bounds.value, neighbourhood.value, relaxation, lower, upper,
                                       low_order_range, passes, prelimit, evaluation or "")
        self.densities = density
        self.fluxes = density.manifold.space(density.type.degree - 1, density.type.orientation)
        self.steps = GlobalSpace(density.manifold, 1)
        self.bounds = bounds
        self.neighbourhood = neighbourhood

    def _call(self, on_forms, on_expressions, alpha, low, high, dt, carrier_flux, carrier):
        from declib.composed import Expr, ScalarExpr, component

        if carrier is not None and carrier_flux is None:
            raise TypeError("LimitedFlux: a carrier needs its flux (carrier_flux)")
        moving = [None if e is None else e._impl for e in (carrier_flux, carrier)]
        if isinstance(alpha, Form):
            out = self.fluxes.zeros()
            on_forms(alpha._impl, low._impl, high._impl, float(dt), *moving, out._impl)
            return out
        step = component(dt, 0) if isinstance(dt, Expr) else ScalarExpr._of(dt)
        node = on_expressions(alpha._impl, low._impl, high._impl, step._impl, *moving)
        return _node(node, self.fluxes, (self,), [e for e in (alpha, low, high, step, carrier_flux, carrier) if e is not None])

    def __call__(self, alpha, low, high, dt, carrier_flux=None, carrier=None):
        r"""The limited flux.

        Parameters
        ----------
        alpha, low, high : Form or ~declib.composed.Expr
            The density, the low-order and the high-order flux: all forms, or all expressions for a node of
            their graph.
        dt : float, ~declib.composed.ScalarExpr or ~declib.composed.Expr
            The time step. In a graph it may be a scalar expression, or an expression of :attr:`steps`, and the
            node is differentiable in it.
        carrier_flux : Form or ~declib.composed.Expr, optional
            The flux :math:`G` of the carrier: the mass flux, or the volume flux of the velocity. Left out, the
            volumes of the cells do not change.
        carrier : Form or ~declib.composed.Expr, optional
            The carrier :math:`\mu` before the step, a density such as the mass; the volume where left out.
        """
        return self._call(self._impl.apply, self._impl.node, alpha, low, high, dt, carrier_flux, carrier)

    def blend(self, alpha, low, high, dt, carrier_flux=None, carrier=None):
        r"""The factors :math:`\theta`, one number per face, for the arguments of a call.

        A graph that needs the factors and the flux calls this once and takes
        ``low + valuewise.multiply(theta, high - low)``.
        """
        return self._call(self._impl.blend, self._impl.blend_node, alpha, low, high, dt, carrier_flux, carrier)
