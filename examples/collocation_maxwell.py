"""Maxwell's equations with explicit high-order Hodge stars on a mapped grid.

The Python version of examples/collocation_maxwell.cpp:

    dB/dt = -d E,   dD/dt = d~ H,   H = star B,   E = star~ D

with B a straight 2-form, E a straight 1-form and D, H their twisted duals.
A time step applies two stars: B to H and D to E. With the metric of every
pair on the primal side the second is a CG solve with the mass matrix of the
1-forms; ``HodgeOptions.sparse_from`` puts the metric of the pair of primal
1-cells on the dual side instead, so that both stars of a step are explicit
(the order-4 collocation star).

Part 1: a standing wave E = z sin(2 pi x) cos(2 pi t) in the periodic unit
cube under the smooth map x = xi + 0.04 prod_b sin(2 pi xi_b). Leapfrog keeps
its discrete energy <D, E>_P + <B^{m-1/2}, H^{m+1/2}>_P to round-off (both
stars are symmetric in the cross pairing P, and d~ is the adjoint of d in it).
The example prints the energy drift, the error of E after one period, the
number of Krylov solves and the time per step, with the metric on the dual
side and on the primal side.

Part 2: a perfectly conducting cavity at order 2, with the metric-averaged
star on the dual side for the 1-cells (E = 0 on the wall edges, D removed on
their dual cells): the energy is conserved to round-off. The metric-averaged
stars are first order in the rows next to the walls, so the error of E is
first order in the 2-norm and about 2e-2 in the max norm. At orders 4 and 6
the collocation star with the metric on the dual side loses that with walls,
which is why part 1 is periodic (see the user guide, "Metric on the dual
side").

Options: -maxwell_n (cells per axis, default 12), -maxwell_order (4 or 6).
"""

import math
import sys
import time

import numpy as np
import petsc4py

petsc4py.init(sys.argv)
from petsc4py import PETSc  # noqa: E402

import declib as dl  # noqa: E402


def ksp_solves():
    """KSPSolve calls so far (PETSc's default log)."""
    return PETSc.Log.Event("KSPSolve").getPerfInfo()["count"]


def wavy(xi):
    """x = xi + 0.04 prod_b sin(2 pi xi_b) (1, 1, 1): the unit cube with curved grid lines."""
    s = 0.04 * np.prod(np.sin(2 * np.pi * xi), axis=1)
    return xi + s[:, None]


def cube(N, walls, width):
    b = dl.Boundary.GHOSTED if walls else dl.Boundary.PERIODIC
    topo = dl.StagTopology((N, N, N), boundary=b, stencil_width=width)
    return dl.DiscreteManifold(topo, dl.AnalyticGeometry(topo, wavy))


def leapfrog(M, N, h, cfl, walls):
    """One period of the standing wave (walls: the PEC cavity mode). Returns the energy drift,
    the max and 2-norm errors of E (relative), the Krylov solves and the seconds per step."""
    V1 = M.space(1, dl.Orientation.STRAIGHT)  # E
    VD = V1.dual_space()                      # D
    V2 = M.space(2, dl.Orientation.STRAIGHT)  # B
    starE, starB = dl.HodgeStar(VD, h), dl.HodgeStar(V2, h)
    d = dl.ExteriorDerivative(V1)
    dt = dl.ExteriorDerivative(starB.range)
    if h.scheme == dl.HodgeScheme.COLLOCATION:
        P1, P2 = dl.CrossPairing(VD, h), dl.CrossPairing(V2, h)
    else:
        P1, P2 = dl.TopologicalPairing(VD), dl.TopologicalPairing(V2)
    wall = V1.boundary_indices(dl.BoundaryRegion.all()) if walls else None

    def pec(f):
        if wall is not None:
            f.vec.setValues(wall.getIndices(), np.zeros(wall.getLocalSize()))
            f.vec.assemble()
        return f

    if walls:
        def e0(x, y, z):
            return (0 * x, 0 * x, np.sin(np.pi * x) * np.sin(np.pi * y))
        omega = math.sqrt(2) * math.pi
    else:
        def e0(x, y, z):
            return (0 * x, 0 * x, np.sin(2 * np.pi * x))
        omega = 2 * math.pi
    Ee = V1.from_function(e0, order=6, kind=dl.FieldKind.ONE_FORM)
    D = pec(VD.from_function(e0, order=6, kind=dl.FieldKind.N_MINUS_ONE_FORM))  # fluxes through the dual faces
    E = pec(starE(D))

    T = 2 * math.pi / omega
    steps = math.ceil(T / (cfl / N))
    tau = T / steps
    dE = d(E)
    B = V2.zeros().axpy(-tau / 2, dE)
    Bold = V2.zeros().axpy(tau / 2, dE)
    H = starB(B)
    W0 = P1(D, E) + P2(Bold, H)
    drift = 0.0
    before = ksp_solves()
    t0 = time.perf_counter()
    for _ in range(steps):
        D.axpy(tau, pec(dt(H)))
        E = pec(starE(D))
        Bold = B.copy()
        B.axpy(-tau, d(E))
        H = starB(B)
        drift = max(drift, abs(P1(D, E) + P2(Bold, H) - W0) / W0)
    seconds = (time.perf_counter() - t0) / steps
    solves = ksp_solves() - before
    err = E.copy()
    err -= Ee  # after one period E is back to E^0
    return drift, err.norm("max") / Ee.norm("max"), err.norm("2") / Ee.norm("2"), solves, seconds


def main():
    PETSc.Log.begin()
    opts = PETSc.Options()
    N = opts.getInt("maxwell_n", 12)
    order = opts.getInt("maxwell_order", 4)
    M = cube(N, False, order // 2 - 1)
    dual = dl.HodgeOptions.collocation(order)
    dual.sparse_from = (None, dl.Complex.DUAL, None, None)  # E = star~ D explicit
    primal = dl.HodgeOptions.collocation(order)
    print = PETSc.Sys.Print
    print(f"periodic map, {N}^3 cells, collocation order {order}, one period:")
    a = leapfrog(M, N, dual, 0.1, False)
    print("  metric of the 1-cells on the dual side:   energy drift %.1e, error of E %.2e (max) %.2e (2-norm), "
          "Krylov solves %d, %.3f s per step" % a)
    b = leapfrog(M, N, primal, 0.1, False)
    print("  metric of the 1-cells on the primal side: energy drift %.1e, error of E %.2e (max) %.2e (2-norm), "
          "Krylov solves %d, %.3f s per step" % b)
    ma = dl.HodgeOptions.metric_averaged()
    ma.sparse_from = (None, dl.Complex.DUAL, None, None)
    c = leapfrog(cube(N, True, 1), N, ma, 0.2, True)
    print(f"PEC cavity, {N}^3 cells, metric-averaged order 2 (1-cells on the dual side): energy drift {c[0]:.1e}, "
          f"error of E {c[1]:.2e} (max) {c[2]:.2e} (2-norm), Krylov solves {c[3]}")
    if a[0] > 1e-11 or a[3] != 0 or a[1] > 0.05 or c[0] > 1e-11 or c[3] != 0 or c[2] > 0.1:
        print("unexpected result")
        sys.exit(1)


if __name__ == "__main__":
    main()
