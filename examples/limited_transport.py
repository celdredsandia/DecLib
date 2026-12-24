"""A density and a tracer kept within local bounds up to the full Courant number.

The density h and the tracer density q = sigma h are twisted 2-forms (cells),
moved by a flux X that shears and compresses:

    h_t + d G = 0,  q_t + d Q = 0.

Each flux is limited inside the time step (``LimitedFlux``): it blends the
upwind flux, which keeps bounds, with a WENO flux, which is accurate,

    G = G_L + theta (G_H - G_L),

as far as the bounds of every cell allow. The bounds come from the cell and its
neighbours before the step:

- for h, relative to the volume that X moves (``carrier_flux=X``), so that h
  grows where the flow compresses and nowhere else;
- for q, relative to the density that G moves (``carrier_flux=G, carrier=h``),
  so that they are bounds of the mixing ratio sigma, whatever the flow does.

One graph takes both steps, so its evaluation compiles into kernels and it has
derivatives in h, q and the time step. The program checks every bound in every
stage of SSP-RK3, at 0.8 of the largest step for which the upwind flux of h keeps
them, and does the same without limiting.

The same program in C++ is examples/limited_transport.cpp.
"""

import math

from petsc4py import PETSc

import declib as dl
from declib.valuewise import divide, multiply

N = 48
weno = dl.ExtrusionScheme(dl.Reconstruction.WENO5)
topo = dl.StagTopology((N, N), stencil_width=weno.stencil_width + 1)
M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo, lengths=(1.0, 1.0)), dl.GridMapping.twisted_on_primal())
V, W = M.space(2, dl.Orientation.TWISTED), M.space(1, dl.Orientation.TWISTED)
d = dl.ExteriorDerivative(W)




def velocity(x, y):
    s, t = math.sin(math.pi * x), math.sin(math.pi * y)
    return (s * s * math.sin(2 * math.pi * y) + 0.25 * math.sin(2 * math.pi * x), -t * t * math.sin(2 * math.pi * x))


def density(x, y):
    return 1.0 if math.hypot(x - 0.35, y - 0.4) < 0.2 else 0.1


def mixing_ratio(x, y):
    return 2.0 if x + 0.3 * y < 0.5 else 1.0


X = W.from_vector_field(velocity, dl.FieldKind.N_MINUS_ONE_FORM)
volume = V.from_function(lambda x, y: 1.0)
h0 = V.from_function(density)
q0 = V.from_function(lambda x, y: mixing_ratio(x, y) * density(x, y))

# The step: X takes 0.8 of its volume from the cell that it empties most. The bounds of q ask the same of h: no cell
# may give away more than it holds. The accurate flux takes a little more than the upwind one, so 0.8 and not 1.
limited = dl.LimitedFlux(V)
outflow = dl.FluxLimiter(V).outflow
dt = 0.8 / divide(outflow(X), volume).vec.max()[1]
time_step = limited.steps.form([dt])

# One Euler step of (h, q), as a graph of h, q and the time step.
h, q = dl.Expr.argument(V, "h"), dl.Expr.argument(V, "q")
U, tau = dl.Expr.parameter(X, "X"), dl.Expr.parameter(time_step, "dt")
upwind, accurate = dl.FaceValue(V), dl.FaceValue(V, dl.FaceReconstruction.WENO)


def fluxes(limiting):
    """The fluxes of h and q: a face value of h / volume times X, a face value of q / h times the flux of h."""
    c, sigma = divide(h, dl.Expr.parameter(volume)), divide(q, h)
    G = multiply(accurate(c, U), U)
    if limiting:
        G = limited(h, multiply(upwind(c, U), U), G, tau, carrier_flux=U)
    Q = multiply(accurate(sigma, G), G)
    if limiting:
        Q = limited(q, multiply(upwind(sigma, G), G), Q, tau, carrier_flux=G, carrier=h)
    return G, Q


def euler(limiting):
    G, Q = fluxes(limiting)
    step = dl.composed.component(tau, 0)
    return dl.ComposedOperator([h - step * d(G), q - step * d(Q), G], [h, q])


lower, upper = dl.NeighbourExtremum(V, dl.Extremum.MINIMUM), dl.NeighbourExtremum(V, dl.Extremum.MAXIMUM)
moved = volume.copy().axpy(-dt, d(X))  # the volumes after the step


def excess(before, after):
    """How far the values of ``after`` leave the range of each cell and its neighbours in ``before``."""
    below, above = lower(before).axpy(-1.0, after), after.copy().axpy(-1.0, upper(before))
    return max(below.vec.max()[1], above.vec.max()[1])


def run(limiting, steps=40):
    E = euler(limiting)
    state = E.domain_space.zeros()
    state[0].axpy(1.0, h0)
    state[1].axpy(1.0, q0)
    worst = [0.0, 0.0, 0.0]

    def stage(x):
        y = E(x)
        worst[0] = max(worst[0], excess(divide(x[0], volume), divide(y[0], moved)))
        worst[1] = max(worst[1], excess(divide(x[1], x[0]), divide(y[1], y[0])))
        worst[2] = max(worst[2], dt * divide(outflow(y[2]), x[0]).vec.max()[1])
        return y

    def blend(a, y):  # a state + (1 - a) (h, q) of the stage y
        z = state.copy().scale(a)
        for i in range(2):
            z[i].axpy(1.0 - a, y[i])
        return z

    for _ in range(steps):  # SSP-RK3
        state = blend(1.0 / 3.0, stage(blend(0.75, stage(blend(0.0, stage(state))))))
    return state, worst


for limiting in (False, True):
    state, (of_h, of_sigma, given) = run(limiting)
    sigma = divide(state[1], state[0])
    PETSc.Sys.Print(f"{'limited' if limiting else 'WENO alone'}: h / volume in "
                    f"[{divide(state[0], volume).vec.min()[1]:.4f}, {divide(state[0], volume).vec.max()[1]:.4f}], "
                    f"q / h in [{sigma.vec.min()[1]:.6f}, {sigma.vec.max()[1]:.6f}]")
    PETSc.Sys.Print(f"  worst stage: h leaves its bounds by {of_h:.1e}, q / h by {of_sigma:.1e}; "
                    f"a cell gives away {given:.2f} of its h")
    for total, start in ((state[0], h0), (state[1], q0)):
        assert abs(total.vec.sum() - start.vec.sum()) < 1e-12
# Of the limited run.
assert given < 1 and of_h < 1e-12 and of_sigma < 1e-12
