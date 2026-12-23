r"""Bounds for densities that move by face fluxes inside a time step.

A density :math:`a` carried with the mass :math:`h` by one mass flux :math:`F` (integrated over the step),
:math:`h_1 = h_0 - \tilde d F` and :math:`a_1 = a_0 - \tilde d (\sigma F)`, keeps
:math:`c_{\min} h_1 \le a_1 \le c_{\max} h_1` with the face ratio
:math:`\sigma = c_{up} + \theta (\sigma^H - c_{up})`, where :math:`c_{up}` is the ratio of the cell the flux
leaves (:class:`FaceValue`), the outflow of :math:`F` is at most what each cell holds
(:meth:`FluxLimiter.outflow`), the bounds enclose the ratios of a cell and its neighbours
(:class:`NeighbourExtremum`), and :math:`\theta` comes from :meth:`FluxLimiter.factors`.

Examples
--------
One step that keeps the ratio within the range of its neighbours:

.. code-block:: python

    limiter = dl.FluxLimiter(h0.space)
    c_up = dl.FaceValue(h0.space)(c0, F)
    theta = limiter.factors(low, A, lower=lower, upper=upper)
"""

from __future__ import annotations

import enum

from declib import _core
from declib.forms import Form, FormSpace
from declib.stencil import StencilOperator

__all__ = ["Extremum", "FaceReconstruction", "FaceValue", "FluxLimiter", "NeighbourExtremum"]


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

    def factors(self, state: Form, A: Form, lower: Form | None = None, upper: Form | None = None,
                largest: Form | None = None) -> Form:
        r"""One factor :math:`\theta \in [0, 1]` per face with
        :math:`lower \le state - \tilde d (\theta A) \le upper`.

        Parameters
        ----------
        state : Form
            The density without the fluxes, within the bounds.
        A : Form
            The fluxes, a twisted :math:`(n-1)`-form.
        lower, upper : Form, optional
            The bounds, densities; none where left out.
        largest : Form, optional
            The largest factors allowed (default 1).
        """
        theta = self.fluxes.zeros()
        if largest is None:
            theta.fill(1.0)
        else:
            largest.vec.copy(theta.vec)
        self._impl.factors(state._impl, None if lower is None else lower._impl,
                           None if upper is None else upper._impl, A._impl, theta._impl)
        return theta

    def outflow(self, F: Form) -> Form:
        """The sum of the fluxes of ``F`` that leave each cell, a density."""
        out = self.densities.zeros()
        self._impl.outflow(F._impl, out._impl)
        return out
