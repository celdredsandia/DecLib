r"""Bounds for densities that move by face fluxes, and for 0-forms, inside a time step.

A density :math:`a` carried with the mass :math:`h` by one mass flux :math:`F` (integrated over the step),
:math:`h_1 = h_0 - \tilde d F` and :math:`a_1 = a_0 - \tilde d (\sigma F)`, keeps
:math:`c_{\min} h_1 \le a_1 \le c_{\max} h_1` with the face ratio
:math:`\sigma = c_{up} + \theta (\sigma^H - c_{up})`, where :math:`c_{up}` is the ratio of the cell the flux
leaves (:class:`FaceValue`), the outflow of :math:`F` is at most what each cell holds
(:meth:`FluxLimiter.outflow`), the bounds enclose the ratios of a cell and its neighbours
(:class:`NeighbourExtremum`), and :math:`\theta` comes from :meth:`FluxLimiter.factors`.

:class:`LimitedFlux` does the whole for two given fluxes of a density: a high-order flux limited so that a step of
a given size keeps the density within the range of its neighbours. :class:`RatioLimitedFlux` clips the ratio of two
fluxes with no time step. On dual cells that walls cut, :class:`WallFlux` gives what passes through the walls, and both
limit that too. :class:`LimitedRate` limits the rate of change of a 0-form, which has no fluxes, point by point.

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
from declib.operators import RatioBounds, RatioNeighbourhood, SlopeLimiter, TenoCutoff, WenoWeights
from declib.stencil import StencilOperator

__all__ = ["DonorCellFlux", "Extremum", "FaceReconstruction", "FaceValue", "FluxLimiter", "LimitedExchange", "LimitedFlux",
           "LimitedFluxes", "LimitedRate", "NeighbourExtremum", "RatioLimitedFlux", "WallFlux", "WallFluxes"]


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
    TENO = "teno"
    """TENO of order 5 along that line (Fu, Hu and Adams 2016)."""
    LIMITED = "limited"
    """The upwind cell with a limited slope along that line (second order), between the cells beside the face."""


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
    value per face, or the node of an expression graph for :class:`~declib.composed.Expr` inputs. Next to walls WENO
    and TENO fall back to a lower order and then to the mean, a limited slope to the upwind cell. A face in a wall takes
    the value of its cell, or with ``inflow`` what enters there: ``FaceValue(V, inflow=True)(c, F, a, h)`` takes the
    ratio of the exterior values of the density ``a`` and its carrier ``h``
    (:meth:`~declib.forms.Form.set_exterior_values`) where ``F`` enters the domain.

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
    weno_weights : :class:`~declib.operators.WenoWeights`, default :attr:`~declib.operators.WenoWeights.JIANG_SHU`
        The WENO weights, ``JIANG_SHU`` or ``Z``.
    teno_epsilon : float, default 1e-40
        The epsilon of TENO, which only keeps its quotients finite.
    teno_cutoff : float, default 1e-5
        The cutoff :math:`C_T` of TENO.
    teno_cutoff_kind : :class:`~declib.operators.TenoCutoff`, default :attr:`~declib.operators.TenoCutoff.SHARP`
        Its kind.
    teno_steepness : float, default 4
        The steepness of the smooth cutoff.
    slope_limiter : :class:`~declib.operators.SlopeLimiter`, default :attr:`~declib.operators.SlopeLimiter.MONOTONIZED_CENTRAL`
        The limiter of :attr:`FaceReconstruction.LIMITED`.
    inflow : bool, default False
        Whether the operator takes a density and its carrier as two more inputs, whose exterior values say what flows in.

    Raises
    ------
    TypeError
        For another space or WENO order, parameters of TENO out of range, or a grid whose stencil is too narrow.
    """

    def __init__(self, density: FormSpace, reconstruction: FaceReconstruction = FaceReconstruction.UPWIND,
                 weno_order: int = 5, weno_epsilon: float = 1e-6,
                 weno_weights: WenoWeights = WenoWeights.JIANG_SHU, teno_epsilon: float = 1e-40,
                 teno_cutoff: float = 1e-5, teno_cutoff_kind: TenoCutoff = TenoCutoff.SHARP, teno_steepness: float = 4.0,
                 slope_limiter: SlopeLimiter = SlopeLimiter.MONOTONIZED_CENTRAL, inflow: bool = False):
        self._impl = _core.face_value(density._impl, reconstruction.value, weno_order, weno_epsilon, weno_weights.value,
                                      teno_epsilon, teno_cutoff, teno_cutoff_kind is TenoCutoff.SMOOTH, teno_steepness,
                                      slope_limiter.value, inflow)
        self.range = density.manifold.space(density.type.degree - 1, density.type.orientation)
        self.inputs = (density, self.range) + ((density, density) if inflow else ())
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
    inflow : bool, default False
        Whether the operator takes a flux, a density and its carrier as three more inputs: the ratio of their exterior
        values counts for a cell where the flux brings it in through a wall (as ``inflow`` of :class:`FaceValue`).

    Raises
    ------
    TypeError
        For another space.
    """

    def __init__(self, density: FormSpace, which: Extremum, inflow: bool = False):
        self._impl = _core.neighbour_extremum(density._impl, which is Extremum.MAXIMUM, inflow)
        self.range = density
        fluxes = density.manifold.space(density.type.degree - 1, density.type.orientation)
        self.inputs = (density,) + ((fluxes, density, density) if inflow else ())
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


class LimitedFluxes(NamedTuple):
    """A limited flux and what is left of the fluxes through walls. Mirror of :cpp:class:`declib::LimitedFluxes`."""

    flux: object
    """The flux through the faces, an :class:`~declib.composed.Expr`."""
    walls: object
    """The sum of the fluxes out of each cell through its walls, a density."""


class WallFluxes:
    """What passes through the walls of the cells that they cut, for the ``walls`` of a limiter.

    Mirror of :cpp:class:`declib::WallFluxes`, made by :meth:`WallFlux.fluxes` and :meth:`WallFlux.reference`.

    Attributes
    ----------
    axes : list of int
        The bounded axes.
    high, carrier : list of ~declib.composed.Expr
        The fluxes of the density and of its carrier out of the cells, one density per axis.
    """

    def __init__(self, impl, space: FormSpace, refs: tuple, inputs):
        from declib.composed import Expr

        for e in inputs:
            refs += e._refs
        self._impl, self._refs = impl, refs
        self.axes = impl.axes()
        self.high = [Expr._make(e, space, refs) for e in impl.high()]
        self.carrier = [Expr._make(e, space, refs) for e in impl.carrier()]


class WallFlux:
    r"""What a velocity carries through the walls of the dual cells that a wall cuts.

    Mirror of :cpp:class:`declib::WallFlux`. Densities (scalar twisted :math:`n`-forms) on the dual complex of a
    bounded grid have half cells at the walls, and the piece of such a cell that lies in the wall is no value of the
    fluxes. This class gives the flux through it as densities :math:`W_b`, one per bounded axis: what leaves each cell
    beside a wall across the axis, negative for what enters, so that :math:`d F + \sum_b W_b` is the divergence with
    open walls that :class:`~declib.operators.LieDerivative` computes. Where the velocity leaves, the flux of the density
    is extrapolated from inside; where it enters, the density's exterior values enter; without exterior values the
    walls are closed. On a mapped grid these are physical densities and fluxes; a stored carrier that goes through open
    walls there takes its flux from a scheme with ``geometric_carrier``, as the density does.

    The results are stencil statements, differentiable in every input, exterior values included.

    Parameters
    ----------
    density : FormSpace
        The densities.
    outflow_points : int, default 3
        The faces that extrapolate the flux to an outflow wall, 3 or 2.

    Raises
    ------
    TypeError
        For other spaces, a grid without walls, or a stencil width below 3.
    """

    def __init__(self, density: FormSpace, outflow_points: int = 3):
        self._impl = _core.WallFlux(density._impl, outflow_points)
        self.densities = density
        self.axes = self._impl.axes()

    def _nodes(self, impls, inputs):
        return [_node(e, self.densities, (self,), inputs) for e in impls]

    def __call__(self, X, alpha, t) -> list:
        """What leaves the cells, one density per axis of ``axes``.

        Parameters
        ----------
        X : ~declib.composed.Expr
            The velocity as a flux.
        alpha : ~declib.composed.Expr
            The density, with its exterior values.
        t : ~declib.composed.Expr
            Its flux through the faces inside, ``InteriorProduct(...)(X, alpha)``.
        """
        return self._nodes(self._impl.node(X._impl, alpha._impl, t._impl), (X, alpha, t))

    def volume(self, X, alpha) -> list:
        """The volume that leaves the cells where ``alpha`` has exterior values, one density per axis."""
        return self._nodes(self._impl.volume(X._impl, alpha._impl), (X, alpha))

    def fluxes(self, X, alpha, t, carrier=None, carrier_flux=None) -> WallFluxes:
        """The fluxes for the ``walls`` of :class:`RatioLimitedFlux` and :class:`LimitedFlux`.

        Parameters
        ----------
        X, alpha, t : ~declib.composed.Expr
            As for a call.
        carrier, carrier_flux : ~declib.composed.Expr, optional
            A carrier with exterior values and its flux through the faces inside; left out, the volume moved by ``X``.
        """
        if (carrier is None) != (carrier_flux is None):
            raise TypeError("WallFlux: a carrier needs its flux (carrier_flux), and the flux its carrier")
        inputs = [e for e in (X, alpha, t, carrier, carrier_flux) if e is not None]
        moving = [None if e is None else e._impl for e in (carrier, carrier_flux)]
        return WallFluxes(self._impl.fluxes(X._impl, alpha._impl, t._impl, *moving), self.densities, (self,), inputs)

    def reference(self, X, alpha, reference, reference_flux, walls: WallFluxes) -> WallFluxes:
        r"""The fluxes of a reference state through the walls, for the ``reference_walls`` of :class:`LimitedFlux`.

        They pass the walls that are open to ``alpha``, so where ``alpha`` is the reference they are its own fluxes to the
        last digit. Mirror of :cpp:func:`declib::WallFlux::reference`.

        Parameters
        ----------
        X, alpha : ~declib.composed.Expr
            As for a call.
        reference, reference_flux : ~declib.composed.Expr
            The reference state, with exterior values where ``alpha`` has them, and its flux through the faces inside.
        walls : WallFluxes
            The fluxes of ``alpha``, from :meth:`fluxes`.
        """
        impl = self._impl.reference(X._impl, alpha._impl, reference._impl, reference_flux._impl, walls._impl)
        return WallFluxes(impl, self.densities, (self,) + walls._refs, (X, alpha, reference, reference_flux))


def _limited_fluxes(impls, density: FormSpace, fluxes: FormSpace, refs: tuple, inputs, walls: WallFluxes) -> LimitedFluxes:
    """The two expressions of a limiter with walls."""
    refs += walls._refs
    return LimitedFluxes(_node(impls[0], fluxes, refs, inputs), _node(impls[1], density, refs, inputs))


class RatioLimitedFlux:
    r"""A flux whose ratio to the flux of a carrier is clipped into the range of the ratios around the face.

    Mirror of :cpp:class:`declib::RatioLimitedFlux`. For a density :math:`\alpha` with the flux :math:`F` and a carrier
    :math:`\mu` with the flux :math:`G` the result is :math:`G\, \mathrm{clip}(F / G; l, h)`, with the bounds
    :math:`l, h` of the extrusion with a ``carrier`` (:class:`~declib.operators.InteriorProduct`), for any two fluxes and
    on cells cut by walls. No time step enters: the ratios keep their ranges while :math:`1 + c` times what leaves a
    cell of the carrier in a step is no more than it holds, with :math:`c` the ``band``. With the extrusion's own fluxes at
    velocity order 2 the result is that of the extrusion with the carrier.

    Parameters
    ----------
    density : FormSpace
        Scalar twisted :math:`n`-forms of a structured grid.
    bounds : ~declib.operators.RatioBounds, default ``RatioBounds.LOCAL``
        How the bounds of a cell follow from the ratios around it.
    neighbourhood : ~declib.operators.RatioNeighbourhood, default ``RatioNeighbourhood.STAR``
        The cells that bound a cell.
    band : float, default 1
        The width :math:`c` of the interval that a cell's own range allows to what leaves it.
    relaxation : float, default 0.5
        The factor of the widening of ``RELAXED`` and ``SMOOTH_EXTREMA``.
    lower, upper : float, optional
        Bounds of all ratios; ``RatioBounds.GLOBAL`` needs one of them.
    """

    def __init__(self, density: FormSpace, bounds: RatioBounds = RatioBounds.LOCAL,
                 neighbourhood: RatioNeighbourhood = RatioNeighbourhood.STAR, band: float = 1.0,
                 relaxation: float = 0.5, lower: float = -math.inf, upper: float = math.inf):
        self._impl = _core.RatioLimitedFlux(density._impl, bounds.value, neighbourhood.value, band, relaxation, lower,
                                            upper)
        self.densities = density
        self.fluxes = density.manifold.space(density.type.degree - 1, density.type.orientation)
        self.bounds = bounds
        self.neighbourhood = neighbourhood

    def __call__(self, alpha, high, carrier_flux, carrier=None, walls: WallFluxes | None = None):
        r"""The limited flux as a node of a graph; with ``walls`` a :class:`LimitedFluxes`.

        Parameters
        ----------
        alpha, high : ~declib.composed.Expr
            The density and its flux.
        carrier_flux : ~declib.composed.Expr
            The flux :math:`G` of the carrier.
        carrier : ~declib.composed.Expr, optional
            The carrier :math:`\mu`, a density; the volume where left out.
        walls : WallFluxes, optional
            The fluxes through the walls of cut cells (:meth:`WallFlux.fluxes`).
        """
        inputs = [e for e in (alpha, high, carrier_flux, carrier) if e is not None]
        args = (alpha._impl, high._impl, carrier_flux._impl, None if carrier is None else carrier._impl)
        if walls is None:
            return _node(self._impl.node(*args), self.fluxes, (self,), inputs)
        return _limited_fluxes(self._impl.node_walls(*args, walls._impl), self.densities, self.fluxes, (self,), inputs,
                               walls)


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

    Next to a wall where the flow enters, the exterior values of the density count among the neighbours of a cell, over
    those of the carrier where there is one. With a ``reference`` and its flux the local bounds are those of the
    deviation from it, and the reference moves as without a limiter; ``lower`` and ``upper`` bound the density.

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

    def _call(self, name, alpha, low, high, dt, carrier_flux, carrier, walls, reference, reference_flux, reference_walls):
        from declib.composed import Expr, ScalarExpr, component

        on_forms, on_expressions = ((self._impl.apply, self._impl.node) if name == "node"
                                    else (self._impl.blend, self._impl.blend_node))
        if carrier is not None and carrier_flux is None:
            raise TypeError("LimitedFlux: a carrier needs its flux (carrier_flux)")
        if (reference is None) != (reference_flux is None):
            raise TypeError("LimitedFlux: a reference state needs its flux, and the flux its state "
                            "(reference, reference_flux)")
        if (reference_walls is None) != (reference is None or walls is None):
            raise TypeError("LimitedFlux: a reference state needs its fluxes through the walls (reference_walls, "
                            "WallFlux.reference) where the density has them (walls), and none elsewhere")
        moving = [None if e is None else e._impl for e in (carrier_flux, carrier)]
        if isinstance(alpha, Form):
            if walls is not None:
                raise TypeError("LimitedFlux: fluxes through walls need expressions, not forms")
            if reference is not None:
                raise TypeError("LimitedFlux: a reference state needs expressions, not forms")
            out = self.fluxes.zeros()
            on_forms(alpha._impl, low._impl, high._impl, float(dt), *moving, out._impl)
            return out
        step = component(dt, 0) if isinstance(dt, Expr) else ScalarExpr._of(dt)
        inputs = [e for e in (alpha, low, high, step, carrier_flux, carrier, reference, reference_flux)
                  if e is not None]
        args = (alpha._impl, low._impl, high._impl, step._impl, *moving)
        if reference_walls is not None:
            node = getattr(self._impl, name + "_walls_reference")(*args, walls._impl, reference._impl, reference_flux._impl,
                                                                  reference_walls._impl)
            return _limited_fluxes(node, self.densities, self.fluxes, (self,) + reference_walls._refs, inputs, walls)
        if reference is not None:
            node = getattr(self._impl, name + "_reference")(*args, reference._impl, reference_flux._impl)
            return _node(node, self.fluxes, (self,), inputs)
        if walls is None:
            return _node(on_expressions(*args), self.fluxes, (self,), inputs)
        return _limited_fluxes(getattr(self._impl, name + "_walls")(*args, walls._impl), self.densities, self.fluxes, (self,), inputs, walls)

    def __call__(self, alpha, low, high, dt, carrier_flux=None, carrier=None, walls: WallFluxes | None = None,
                 reference=None, reference_flux=None, reference_walls: WallFluxes | None = None):
        r"""The limited flux; with ``walls`` a :class:`LimitedFluxes`.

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
        walls : WallFluxes, optional
            The fluxes through the walls of cut cells (:meth:`WallFlux.fluxes`), for expressions.
        reference, reference_flux : ~declib.composed.Expr, optional
            A reference state and the flux that moves it in the same step (:cpp:struct:`declib::FluxReference`), for
            expressions: the bounds are those of the deviation from it.
        reference_walls : WallFluxes, optional
            With ``walls`` and a ``reference``, what the reference passes through them (:meth:`WallFlux.reference`).
        """
        return self._call("node", alpha, low, high, dt, carrier_flux, carrier, walls, reference, reference_flux,
                          reference_walls)

    def blend(self, alpha, low, high, dt, carrier_flux=None, carrier=None, walls: WallFluxes | None = None,
              reference=None, reference_flux=None, reference_walls: WallFluxes | None = None):
        r"""The factors :math:`\theta`, one number per face, for the arguments of a call; with ``walls`` a
        :class:`LimitedFluxes` with one factor per cell for its walls too.

        A graph that needs the factors and the flux calls this once and takes
        ``low + valuewise.multiply(theta, high - low)``.
        """
        return self._call("blend_node", alpha, low, high, dt, carrier_flux, carrier, walls, reference, reference_flux,
                          reference_walls)


class LimitedRate:
    r"""The rate of change of a 0-form, limited point by point so that a step keeps it within local bounds.

    Mirror of :cpp:class:`declib::LimitedRate`. For a 0-form :math:`f`, its rate :math:`R` (such as :math:`L_X f`) and a step
    :math:`\Delta t`, the limited rate is :math:`\theta R` with

    .. math::

       \theta = \begin{cases} \min(1, (f - m) / (\Delta t\, R)) & R > 0, \\
                              \min(1, (M - f) / (-\Delta t\, R)) & R < 0, \end{cases}

    and :math:`[m, M]` the range of :math:`f` over a point and its neighbours, so :math:`f - \Delta t\, \theta R` stays in it
    whatever the rate and the step are. ``LieDerivative(..., rate_limiter=...)`` uses it for the transport of a 0-form.

    Parameters
    ----------
    functions : FormSpace
        Scalar 0-forms of a structured grid, on either complex.
    bounds : ~declib.operators.RatioBounds, default ``RatioBounds.LOCAL``
        How the bounds of a point follow from the values before the step. ``RELAXED`` and ``SMOOTH_EXTREMA`` need a
        topology stencil width of at least 2.
    neighbourhood : ~declib.operators.RatioNeighbourhood, default ``RatioNeighbourhood.STAR``
        The points that bound a point: ``STAR`` (those along the axes) or ``BLOCK``.
    relaxation : float, default 0.5
        The factor of the widening of ``RELAXED`` and ``SMOOTH_EXTREMA``.
    lower, upper : float, optional
        Bounds of all values, which also cut the local bounds; ``RatioBounds.GLOBAL`` needs one of them.
    evaluation : str, optional
        ``"compiled"`` or ``"pernode"``, for calls on forms.

    Raises
    ------
    TypeError
        For another space, and for options that do not fit together.
    """

    def __init__(self, functions: FormSpace, bounds: RatioBounds = RatioBounds.LOCAL,
                 neighbourhood: RatioNeighbourhood = RatioNeighbourhood.STAR, relaxation: float = 0.5,
                 lower: float = -math.inf, upper: float = math.inf, evaluation: str | None = None):
        self._impl = _core.LimitedRate(functions._impl, bounds.value, neighbourhood.value, relaxation, lower, upper,
                                       evaluation or "")
        self.functions = functions
        self.steps = GlobalSpace(functions.manifold, 1)
        self.bounds = bounds
        self.neighbourhood = neighbourhood

    def _node(self, name, f, rate, dt, *around):
        from declib.composed import Expr, ScalarExpr, component

        step = component(dt, 0) if isinstance(dt, Expr) else ScalarExpr._of(dt)
        inputs = [e for e in (f, rate, step, *around) if e is not None]
        node = getattr(self._impl, name)(f._impl, rate._impl, step._impl, *(None if e is None else e._impl for e in around))
        return _node(node, self.functions, (self,), inputs)

    def __call__(self, f, rate, dt, entering=None, reference=None, reference_rate=None):
        r"""The limited rate.

        Parameters
        ----------
        f, rate : Form or ~declib.composed.Expr
            The 0-form and its rate: both forms, or both expressions for a node of their graph.
        dt : float, ~declib.composed.ScalarExpr or ~declib.composed.Expr
            The time step. In a graph it may be a scalar expression, or an expression of :attr:`steps`, and the
            node is differentiable in it.
        entering : tuple of ~declib.composed.Expr, optional
            The smallest and the largest value that enters through the walls beside each point, :math:`f` itself where
            nothing enters, for expressions: the range of a point covers them.
        reference, reference_rate : ~declib.composed.Expr, optional
            A reference state and its rate, which passes whole, for expressions: the local bounds are those of the
            deviation from it, and ``entering`` holds deviations; ``lower`` and ``upper`` bound the 0-form.
        """
        least, most = (None, None) if entering is None else entering
        if isinstance(f, Form):
            if any(e is not None for e in (least, reference, reference_rate)):
                raise TypeError("LimitedRate: entering values and a reference state need expressions, not forms")
            out = self.functions.zeros()
            self._impl.apply(f._impl, rate._impl, float(dt), out._impl)
            return out
        return self._node("node", f, rate, dt, least, most, reference, reference_rate)

    def factors(self, f, rate, dt, entering=None):
        r"""The factors :math:`\theta`, a 0-form, as an expression of the arguments of a call."""
        return self._node("factors", f, rate, dt, *((None, None) if entering is None else entering))
