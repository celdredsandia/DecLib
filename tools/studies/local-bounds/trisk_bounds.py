#!/usr/bin/env python3
"""Section 5 of the local bounds study (FINDINGS.md): the bounds of the TRiSK edge values.

LeVeque's slotted cylinder, cone and hump, turned once by a solid-body rotation on the periodic unit square: as the
thickness of the mass flux ``r F`` (``MassFluxRatio``, a layer of 0.1 below the shapes) and as the potential
vorticity of a layer of depth 1 (``TriskQ`` with ``QScheme.ACCURATE``). WENO5 edge values, SSP-RK3, the largest outflow of a
cell 0.45 of what it holds. Prints the L1 error relative to the shapes, the range, and the largest excursion of a
cell in one Euler stage beyond the range of itself and its four neighbours. ``cost`` times one evaluation.
``thin`` lets a column fall onto a thin layer in rotation, for several caps of the Coriolis term by the depth
(``TriskQ(depth_ratio=...)``): the part of the run done when the speed passes 100, the largest speed, the relative
change of the energy and the smallest depth.

Usage: trisk_bounds.py shapes [N] | trisk_bounds.py cost [N] | trisk_bounds.py thin [N]   (one rank)
"""
import math
import sys
import time

import numpy as np

import declib as dl

BASE = 0.1


def shapes(x, y):
    r = lambda a, b: math.hypot(x - a, y - b) / 0.15
    if r(0.5, 0.75) <= 1:
        return 1.0 if abs(x - 0.5) >= 0.025 or y >= 0.85 else 0.0
    if r(0.5, 0.25) <= 1:
        return 1 - r(0.5, 0.25)
    if r(0.25, 0.5) <= 1:
        return 0.25 * (1 + math.cos(math.pi * r(0.25, 0.5)))
    return 0.0


def bounds():
    b, near = dl.RatioBounds, dl.RatioNeighbourhood
    yield "none", dl.EdgeBound.NONE
    yield "positive", dl.EdgeBound.POSITIVE
    for kind in (b.LOCAL, b.SMOOTH_EXTREMA):
        for n in near:
            yield f"{kind.value}, {n.value}", dl.EdgeBoundOptions(ratio_bounds=kind, neighbourhood=n)


class Problem:
    def __init__(self, N, what):
        topo = dl.StagTopology((N, N), stencil_width=3)
        M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo), dl.GridMapping.twisted_on_primal())
        self.N, self.what = N, what
        S1, S2 = (M.space(k, dl.Orientation.STRAIGHT) for k in (1, 2))
        T1, T2 = (M.space(k, dl.Orientation.TWISTED) for k in (1, 2))
        self.T1 = T1
        velocity = lambda x, y: (-2 * math.pi * (y - 0.5), 2 * math.pi * (x - 0.5))
        self.V = T1.from_vector_field(velocity, kind=dl.FieldKind.N_MINUS_ONE_FORM)
        if what == "thickness":
            self.d, self.a = dl.ExteriorDerivative(T1), T2.from_function(lambda x, y: BASE + 0.9 * shapes(x, y))
            self.F, self.depth = self.V.copy(), dl.MassFlux(S1)
        else:
            self.d, self.a = dl.ExteriorDerivative(S1), S2.from_function(shapes)
            self.h, self.R = T2.from_function(lambda x, y: 1.0), dl.TriskR(T2)
            self.u = S1.from_vector_field(velocity, kind=dl.FieldKind.ONE_FORM)

    def flux(self, bound):
        """The function that gives the flux of the state ``self.a``."""
        if self.what == "thickness":
            r = dl.MassFluxRatio(self.a, self.F, dl.DepthReconstruction.WENO, bound=bound)

            def value():
                self.F.vec.pointwiseMult(self.V.vec, self.depth.edge_depth(self.a).vec)
                return r(self.F)
            return value
        # The upwind side of the WENO values comes from the velocity, that of the bound from the flux.
        Q = dl.TriskQ(self.T1, scheme=dl.QScheme.ACCURATE, edge=dl.QEdgeReconstruction.WENO, weno_order=5,
                      velocity=self.u, bound=bound, flux=self.V)
        return lambda: Q(dl.trisk_potential_vorticity(self.a, self.h, self.R), self.V)

    def grid(self, form):
        """The cell averages as an array (one rank)."""
        return form.vec.array.reshape(self.N, self.N) * self.N**2


def neighbours(a):
    s = [a] + [np.roll(a, k, axis) for axis in (0, 1) for k in (1, -1)]
    return np.minimum.reduce(s), np.maximum.reduce(s)


def run(p, bound):
    flux, start = p.flux(bound), p.a.copy()
    base, scale = (BASE, 0.9) if p.what == "thickness" else (0.0, 1.0)
    steps = math.ceil(2 * math.pi * p.N / 0.45)
    dt, beyond = 1 / steps, 0.0
    for _ in range(steps):
        a0 = p.a.copy()
        for x, y in ((0, 1), (3 / 4, 1 / 4), (1 / 3, 2 / 3)):
            low, high = neighbours(p.grid(p.a))
            p.a.axpy(-dt, p.d(flux()))
            new = p.grid(p.a)
            beyond = max(beyond, (low - new).max(), (new - high).max())
            p.a.vec.scale(y)
            p.a.axpy(x, a0)
    e, s = p.grid(p.a), p.grid(start)
    return abs(e - s).sum() / abs(s - base).sum(), (e.min() - base) / scale, (e.max() - base) / scale, beyond / scale


def thin_layer(mapping, base, f0, ratio, N):
    """A column of depth 0.5 on a layer of depth ``base``, until the waves have crossed the domain once."""
    g = 10.0
    topo = dl.StagTopology((N, N), stencil_width=3)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo), mapping)
    S0, S1, S2 = (M.space(k, dl.Orientation.STRAIGHT) for k in range(3))
    T1, T2 = M.space(1, dl.Orientation.TWISTED), M.space(2, dl.Orientation.TWISTED)
    K, MF, R = dl.KineticEnergy(S1), dl.MassFlux(S1), dl.TriskR(T2)
    d0, d1, dt1 = dl.ExteriorDerivative(S0), dl.ExteriorDerivative(S1), dl.ExteriorDerivative(T1)
    h = T2.from_function(lambda x, y: base + 0.5 * max(0.0, 1 - ((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.06))
    u, F, f = S1.zeros(), T1.zeros(), S2.from_function(lambda x, y: f0)
    Q = dl.TriskQ(T1, bound=dl.EdgeBound.LOCAL, flux=F, depth_ratio=ratio, mass=h if ratio else None)
    r = dl.MassFluxRatio(h, F, dl.DepthReconstruction.WENO, bound=dl.EdgeBound.POSITIVE)

    def energy():
        e = K(u)
        e.axpy(g / 2, h)
        return e.vec.dot(h.vec) * N * N

    def tendency():
        MF(h, u).vec.copy(F.vec)
        B, kg = S0.zeros(), K(u)
        kg.axpy(g, h)
        kg.vec.copy(B.vec)
        B.vec.scale(N * N)
        QF = Q(dl.trisk_potential_vorticity(d1(u) + f, h, R), F)
        return -dt1(r(F)), -(QF + r.pairing_adjoint()(d0(B)))

    wave = math.sqrt(0.5 * g)
    e0, t, end, fastest, least = energy(), 0.0, 1.25 / wave, 0.0, 1.0
    while t < end:
        speed = N * u.norm("max")
        fastest = max(fastest, speed)
        if fastest > 100:
            break
        dt = min(0.2 / N / wave, 0.5 / (N * 8 * max(speed, 1e-12)), end - t)
        h0, u0 = h.copy(), u.copy()
        for a, b in ((0, 1), (3 / 4, 1 / 4), (1 / 3, 2 / 3)):
            kh, ku = tendency()
            for x, k, x0 in ((h, kh, h0), (u, ku, u0)):
                x.axpy(dt, k)
                x.vec.scale(b)
                x.axpy(a, x0)
        least = min(least, h.vec.min()[1] * N * N)
        t += dt
    return t / end, fastest, energy() / e0 - 1, least


def thin(N):
    print(f"# column of depth 0.5 on a thin layer, N = {N}\n"
          f"{'mapping':<20}{'layer':>8}{'f':>5}{'ratio':>7}{'done':>8}{'speed':>10}{'energy':>11}{'depth':>11}")
    for name in ("straight_on_primal", "twisted_on_primal"):
        for base in (1e-3, 1e-5):
            for f0 in (2.0, 10.0):
                for ratio in (0, 1, 2, 4):
                    done, speed, e, least = thin_layer(getattr(dl.GridMapping, name)(), base, f0, ratio, N)
                    print(f"{name:<20}{base:>8.0e}{f0:>5.0f}{ratio:>7}{done:>8.2f}{speed:>10.3g}{e:>11.1e}"
                          f"{least:>11.1e}", flush=True)


def main():
    mode, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0
    if mode == "thin":
        thin(N or 16)
        return
    for what in ("thickness", "potential vorticity"):
        if mode == "shapes":
            print(f"# {what}, rotation, N = {N or 100}\n{'bound':<22}{'L1':>10}{'min':>12}{'max':>10}{'excursion':>12}")
            for name, b in bounds():
                e, low, high, beyond = run(Problem(N or 100, what), b)
                print(f"{name:<22}{e:>10.4f}{low:>12.2e}{high:>10.4f}{beyond:>12.2e}", flush=True)
        else:
            print(f"# {what}, one evaluation, N = {N or 256}\n{'bound':<22}{'ms':>10}")
            for name, b in bounds():
                f, best = Problem(N or 256, what).flux(b), math.inf
                for _ in range(25):
                    t = time.perf_counter()
                    f()
                    best = min(best, time.perf_counter() - t)
                print(f"{name:<22}{1e3 * best:>10.2f}", flush=True)


main()
