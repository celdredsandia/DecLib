"""The rotating shallow water equations with the TRiSK operators.

Mass h (twisted 2-form), velocity u (straight 1-form)::

    h_t = -d~(r F),   u_t = -Q(q) F - r dB,   q = (d u + f) / (R h)

with the mass flux F = MassFlux(h, u), the Bernoulli function
B = (K + g h) / |c| and r the MassFluxRatio of the depth reconstruction
(r = 1 for the centred rule). The semi-discrete equations conserve the
energy for every depth reconstruction and wall closure; RK4 keeps it to
time-stepping error. Mass and total circulation are exact, and q = 1 stays
1 with the centred depth. See trisk_shallow_water.cpp for the C++ version
with more runs.
"""

import math
import sys

import declib as dl

g = 10.0


def run(mapping, walls, rec, q_one, label, N=12, steps=40):
    topo = dl.StagTopology((N, N), boundary=dl.Boundary.GHOSTED if walls else dl.Boundary.PERIODIC,
                           stencil_width=3)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo), mapping)
    S0, S1, S2 = (M.space(k, dl.Orientation.STRAIGHT) for k in range(3))
    T1, T2 = M.space(1, dl.Orientation.TWISTED), M.space(2, dl.Orientation.TWISTED)
    K, MF, R, Q = dl.KineticEnergy(S1), dl.MassFlux(S1), dl.TriskR(T2), dl.TriskQ(T1)
    d0, d1, dt1 = dl.ExteriorDerivative(S0), dl.ExteriorDerivative(S1), dl.ExteriorDerivative(T1)
    meas = dl.trisk_cell_measures(T2)
    m1 = mapping == dl.GridMapping.twisted_on_primal()
    closure = dl.TriskWallClosure(S1) if walls and m1 else None

    h = T2.from_function(lambda x, y: 1 + 0.05 * math.exp(-((x - 0.3) ** 2 + (y - 0.6) ** 2) / 0.02))
    u = S1.zeros()
    ub = closure.wall_circulation_space.zeros() if closure else None
    if closure:
        u.set_boundary_values(ub)
    f = R(h) if q_one else S2.from_function(lambda x, y: 10.0)
    qb = 1.0 if q_one else 10.0  # q at the walls, where h = 1

    def pv(h, u):
        q = dl.trisk_potential_vorticity(d1(u) + f, h, R)
        if walls and not m1:
            q.set_boundary_values(dl.BoundaryRegion.all(), lambda x, y: qb)
        return q

    def bernoulli(h, u):
        kg = K(u)
        kg.axpy(g, h)
        B = S0.zeros()
        B.vec.pointwiseDivide(kg.vec, meas.vec)
        return B

    def energy(h, u):
        depth = T2.zeros()
        depth.vec.pointwiseDivide(h.vec, meas.vec)
        return depth.vec.dot(K(u).vec) + 0.5 * g * depth.vec.dot(h.vec)

    def tendency(h, u):
        F = MF(h, u)
        B = bernoulli(h, u)
        QF = Q(pv(h, u), F)
        r = dl.MassFluxRatio(h, F, rec)
        ht = -dt1(r(F))
        ubt = None
        if closure:
            closure.set_wall_bernoulli(QF, B)
            ubt = closure.wall_circulation_tendency(B)
        ut = -(QF + r.pairing_adjoint()(d0(B)))
        return ht, ut, ubt

    e0, m0, c0 = energy(h, u), h.vec.sum(), d1(u).vec.sum()
    dt = 0.2 / N / math.sqrt(g)
    for _ in range(steps):
        ks = []
        for a in (0.0, 0.5, 0.5, 1.0):
            hs, us = h.copy(), u.copy()
            bs = ub.copy() if closure else None
            if ks:
                hs.axpy(a * dt, ks[-1][0])
                us.axpy(a * dt, ks[-1][1])
                if closure:
                    bs.axpy(a * dt, ks[-1][2])
            if closure:
                us.set_boundary_values(bs)
            ks.append(tendency(hs, us))
        for w, (kh, ku, kb) in zip((1 / 6, 1 / 3, 1 / 3, 1 / 6), ks):
            h.axpy(w * dt, kh)
            u.axpy(w * dt, ku)
            if closure:
                ub.axpy(w * dt, kb)
        if closure:
            u.set_boundary_values(ub)

    de = abs(energy(h, u) - e0) / e0
    dm = abs(h.vec.sum() - m0) / m0
    dc = abs(d1(u).vec.sum() - c0)
    line = f"{label:<44} energy {de:.1e}  mass {dm:.1e}  circulation {dc:.1e}"
    ok = de < 1e-6 and dm < 1e-13 and dc < 1e-11
    if q_one:
        q = pv(h, u)
        q.vec.shift(-1.0)
        dq = q.norm("max")
        line += f"  |q - 1| {dq:.1e}"
        ok = ok and (rec != dl.DepthReconstruction.CENTERED or dq < 1e-11)
    print(line)
    return ok


m2, m1 = dl.GridMapping.straight_on_primal(), dl.GridMapping.twisted_on_primal()
C, W = dl.DepthReconstruction.CENTERED, dl.DepthReconstruction.WENO
ok = all([
    run(m2, False, C, False, "straight_on_primal periodic"),
    run(m2, True, C, True, "straight_on_primal box, q = 1"),
    run(m1, True, C, True, "twisted_on_primal box, wall closure, q = 1"),
    run(m2, True, W, False, "straight_on_primal box, WENO5 depth"),
])
if not ok:
    print("a conserved quantity drifted")
    sys.exit(1)
