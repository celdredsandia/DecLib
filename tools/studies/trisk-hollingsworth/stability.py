"""Linear stability of the TRiSK shallow water equations about a uniform flow.

Hollingsworth, Kallberg, Renner and Burridge (1983) found near-grid-scale
growth of vector-invariant C-grid models with small equivalent depths;
Bell, Peixoto and Thuburn (2017) traced it to the kinetic energy. This
study linearizes the f-plane equations about a uniform flow ``U`` along
the grid lines (or at an angle) and a uniform depth ``H``, assembles the
Jacobian by central differences (exact: the tendencies are quadratic) and
reports the largest growth rate ``max Re(lambda)`` in units of ``U / dx``.

Two momentum equations:

- ``height``: the non depth-weighted (height coordinate) form of HKRB and
  Bell et al., ``u_t = -Q(q) F(H, u) - d0 B`` with ``q = (d u + f) / (R H)``
  and the mass ``H`` fixed in the vorticity flux;
- ``shallow-water``: the energy-conserving shallow water equations,
  ``q = (d u + f) / (R h)``, ``u_t = -Q(q) F(h, u) - d0 B``.

Both use ``h_t = -d~ F(h, u)`` and ``B = (K(u) + g h) / |c|``.

Usage: python stability.py [N] (default 12; periodic N x N grid on the unit square)
"""

import itertools
import math
import sys

import numpy as np

import declib as dl

N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
# The vorticity flux of the height form uses the combinatorial mass flux
# (only the kinetic energy changes, as in HKRB and NEMO).
PLAIN_VORTICITY_FLUX = False


def build(mapping, phi, qscheme, blend=0.75, cross_weight=0.25):
    topo = dl.StagTopology((N, N), boundary=dl.Boundary.PERIODIC)
    M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo), mapping)
    S0, S1, S2 = (M.space(k, dl.Orientation.STRAIGHT) for k in range(3))
    T1, T2 = M.space(1, dl.Orientation.TWISTED), M.space(2, dl.Orientation.TWISTED)
    ops = dict(
        S0=S0, S1=S1, S2=S2, T1=T1, T2=T2,
        K=dl.KineticEnergy(S1, phi, blend=blend, cross_weight=cross_weight),
        MF=dl.MassFlux(S1, phi, blend=blend, cross_weight=cross_weight),
        MF0=dl.MassFlux(S1),
        R=dl.TriskR(T2), Q=dl.TriskQ(T1, qscheme),
        d0=dl.ExteriorDerivative(S0), d1=dl.ExteriorDerivative(S1), dt1=dl.ExteriorDerivative(T1),
        meas=dl.trisk_cell_measures(T2),
    )
    return ops


def tendency(o, h, u, f, g, H, form):
    hm = o["meas"].copy()
    hm.vec.scale(H)
    mass = hm if form == "height" else h
    F = o["MF"](h, u)
    Fq = (o["MF0"] if PLAIN_VORTICITY_FLUX else o["MF"])(mass, u)
    q = dl.trisk_potential_vorticity(o["d1"](u) + f, mass, o["R"])
    kg = o["K"](u)
    kg.axpy(g, h)
    B = o["S0"].zeros()
    B.vec.pointwiseDivide(kg.vec, o["meas"].vec)
    ht = -o["dt1"](F)
    ut = -(o["Q"](q, Fq) + o["d0"](B))
    return ht, ut


def growth(mapping, phi, qscheme, form, U, angle, c, f0, blend=0.75, cross_weight=0.25):
    """max Re(lambda) dx / U of the equations linearized about the uniform flow."""
    o = build(mapping, phi, qscheme, blend, cross_weight)
    H = 1.0
    g = c * c / H
    h0 = o["meas"].copy()
    h0.vec.scale(H)
    u0 = o["S1"].from_function(lambda x, y: (U * math.cos(angle), U * math.sin(angle)), kind=dl.FieldKind.ONE_FORM)
    f = o["S2"].from_function(lambda x, y: f0)
    nh, nu = h0.vec.getSize(), u0.vec.getSize()
    n = nh + nu
    J = np.zeros((n, n))
    eps = 1e-4
    for j in range(n):
        cols = []
        for s in (1, -1):
            h, u = h0.copy(), u0.copy()
            if j < nh:
                h.vec.setValue(j, h.vec.getValue(j) + s * eps)
                h.vec.assemble()
            else:
                u.vec.setValue(j - nh, u.vec.getValue(j - nh) + s * eps)
                u.vec.assemble()
            ht, ut = tendency(o, h, u, f, g, H, form)
            cols.append(np.concatenate([ht.vec.getArray().copy(), ut.vec.getArray().copy()]))
        J[:, j] = (cols[0] - cols[1]) / (2 * eps)
    lam = np.linalg.eigvals(J)
    dx = 1.0 / N
    return lam.real.max() * dx / U


def main():
    m2, m1 = dl.GridMapping.straight_on_primal(), dl.GridMapping.twisted_on_primal()
    C, B, H = dl.PhiScheme.COMBINATORIAL, dl.PhiScheme.BLENDED, dl.PhiScheme.HOLLINGSWORTH
    schemes = [("combinatorial", C, 0.75, 0.25), ("blended 0.75", B, 0.75, 0.25), ("blended 0.625", B, 0.625, 0.25),
               ("HKRB 1/3", H, 0.75, 1 / 3), ("hollingsworth 1/4", H, 0.75, 0.25)]
    print(f"periodic {N} x {N}; growth rate max Re(lambda) dx / U; U = 1; f in units of U / dx")
    for mapping, mname in ((m2, "straight_on_primal"), (m1, "twisted_on_primal")):
        for qs in (dl.QScheme.ENERGY_CONSERVING, dl.QScheme.ACCURATE):
            for form in ("height", "shallow-water"):
                print(f"\n{mname}, Q {qs.value}, {form}")
                print(f"{'c/U':>6} {'f':>5} {'angle':>6} " + " ".join(f"{s[0]:>17}" for s in schemes))
                for c, f0, angle in itertools.product((0.1, 0.3, 1.0), (0.0, 0.1, 0.5), (0.0, 0.3, 0.785)):
                    rates = [growth(mapping, p, qs, form, 1.0, angle, c, f0 * N, b, w) for _, p, b, w in schemes]
                    print(f"{c:6.2f} {f0:5.2f} {angle:6.3f} " + " ".join(f"{r:17.2e}" for r in rates))
                    sys.stdout.flush()


if __name__ == "__main__":
    main()
